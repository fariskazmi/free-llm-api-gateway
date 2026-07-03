"""Golden harness: a fresh ModelPool with fake keys, deterministic candidates,
and provider I/O stubbed at the HTTP/SDK boundary (NOT at _attempt_generation —
the point is to exercise each provider's real request/parse code).

Redis seam (P0.6 sanctioned deviation): the engine binds redis via
``llm_gateway._host``, NOT via the shared ``mock_redis`` fixture (which since
P0.3 only patches ``src.core.redis.redis_client`` and no longer reaches the
engine). We patch the canonical ``_host.redis_client`` seam directly so the suite
never writes real ``ai:*`` keys against the dev container's reachable Redis.
Durable DB writes are already gated off by ``DURABLE_STATE_ENABLED=false``
(tests/conftest.py), so no persistence escapes the harness.
"""

import json
import pathlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from llm_gateway.client import InProcessTransport, LLMGatewayClient
from llm_gateway.client.transports import HTTPTransport, LoopbackTransport
from llm_gateway.engine import model_pool_facade as facade
from llm_gateway.settings import gateway_settings

GOLDEN_HTTP_TOKEN = "golden-http-secret"

TRANSCRIPTS = pathlib.Path(__file__).parent / "transcripts"

FAKE_KEYS = {
    "GEMINI_API_KEY": "fake-gemini",
    "OPENROUTER_API_KEY": "fake-or",
    "NVIDIA_API_KEY": "fake-nv",
    "CLOUDFLARE_ACCOUNT_ID": "fake-acct",
    "CLOUDFLARE_API_KEY": "fake-cf",
    "MISTRAL_API_KEY": "fake-mi",
    "CEREBRAS_API_KEY": "fake-ce",
    "OPENCODEZEN_API_KEY": "fake-oz",
    "GROQ_API_KEY": "fake-gq",
    "COHERE_API_KEY": "fake-co",
    "GITHUB_MODELS_TOKEN": "fake-gh",
    "HUGGINGFACE_TOKEN": "fake-hf",
    "VERCEL_AI_GATEWAY_API_KEY": "fake-vc",
    "ZAI_API_KEY": "fake-za",
    "LLM7_API_KEY": "fake-l7",
    "KILOCODE_API_KEY": "fake-kc",
    "OLLAMA_API_KEY": "fake-ol",
}


def load_transcript(provider: str, mode: str) -> dict:
    """{"status": 200, "body": {...}} — the provider's canned HTTP/SDK response."""
    return json.loads((TRANSCRIPTS / f"{provider}__{mode}.json").read_text())


async def _async_noop(*args, **kwargs):
    return None


@pytest.fixture
def engine_redis_mock(monkeypatch):
    """Patch the canonical engine redis seam (``_host.redis_client``).

    The engine reads redis exclusively through this binding; the shared
    ``mock_redis`` fixture patches ``src.core.redis.redis_client`` which the
    engine no longer imports, so it would NOT intercept engine writes.
    """
    import llm_gateway._host as host

    mock = AsyncMock()
    # redis-py's async client exposes .pipeline() SYNCHRONOUSLY (only .execute() is
    # awaited). A bare AsyncMock would make .pipeline() return an un-awaited
    # coroutine, leaking a RuntimeWarning from the metrics background task; mirror
    # the real interface so background persistence absorbs cleanly into the mock.
    pipe = MagicMock()
    pipe.execute = AsyncMock(return_value=[])
    mock.pipeline = MagicMock(return_value=pipe)
    monkeypatch.setattr(host, "redis_client", mock)
    return mock


@pytest.fixture
def stub_httpx(monkeypatch):
    """Route every outbound httpx request to the transcript keyed by test state.

    All HTTP providers construct ``httpx.AsyncClient(timeout=...)`` at call time
    and reference ``httpx.AsyncClient`` off the module, so injecting a
    ``MockTransport`` into every constructed client captures 100% of provider I/O.
    """
    state = {"provider": None, "mode": None, "requests": []}

    def handler(request: httpx.Request) -> httpx.Response:
        state["requests"].append(request)
        canned = load_transcript(state["provider"], state["mode"])
        return httpx.Response(canned["status"], json=canned["body"])

    real_client = httpx.AsyncClient

    def patched_client(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", patched_client)
    return state


@pytest.fixture
def stub_gemini(monkeypatch):
    """Gemini goes through the google-genai SDK, not httpx: stub the credential
    client so ``client.aio.models.generate_content(...)`` returns the transcript.

    ``parsed`` is forced to ``None`` so all three modes exercise the engine's own
    text-extraction + validation ladder (``_extract_json_payload`` +
    ``model_validate_json``) rather than the SDK's opaque native decode. The
    engine reads only ``.text``/``.parsed`` off the response (verified in the
    ``provider == "gemini"`` branch of ``_attempt_generation``).
    """
    state = {"mode": None, "requests": [], "configs": []}

    class _FakeModels:
        async def generate_content(self, **kwargs):
            state["requests"].append(kwargs)
            state["configs"].append(kwargs.get("config"))
            canned = load_transcript("gemini", state["mode"])
            return SimpleNamespace(
                text=canned["body"]["text"],
                parsed=None,
                headers={},
                candidates=canned["body"].get("candidates", []),
            )

    fake_client = SimpleNamespace(aio=SimpleNamespace(models=_FakeModels()))
    monkeypatch.setattr(
        facade.ModelPool, "_get_credential_client", lambda self, credential: fake_client
    )
    return state


@pytest.fixture
def golden_pool(monkeypatch, engine_redis_mock):
    """Fresh, isolated pool: fake keys on gateway_settings, registry/state loads
    skipped, one certified record per provider (installed per-test via factories).
    """
    for field, value in FAKE_KEYS.items():
        monkeypatch.setattr(gateway_settings, field, value)
    monkeypatch.setattr(gateway_settings, "AI_MODEL_REGISTRY_ENABLED", True)
    pool = facade.ModelPool()
    # Deterministic: no lazy registry loads, no state reloads mid-test.
    monkeypatch.setattr(pool, "_ensure_registry_loaded", _async_noop)
    monkeypatch.setattr(pool, "_load_provider_state", _async_noop)
    return pool


def _build_http_asgi_client(golden_pool, monkeypatch, *, token=GOLDEN_HTTP_TOKEN):
    """Wire the golden ``pool`` behind the REAL service app over ASGITransport.

    The app's generate route calls ``serve_generate(request)`` against the module
    singleton; we wrap it to inject ``golden_pool`` (and point the can-generate
    route's ``model_pool`` at it) so the whole request -> route -> serialize ->
    response path runs through real HTTP routing with the golden pool's
    candidates. Returns ``(HTTPTransport, http_client)``; the caller closes the
    client.

    Ordering: this MUST be built before ``stub_httpx`` patches
    ``httpx.AsyncClient`` (fixture order guarantees golden_client precedes
    stub_httpx), so the client keeps its ASGITransport rather than being handed a
    provider MockTransport meant for engine-side outbound calls.
    """
    from llm_gateway.service import app as app_module
    from llm_gateway.service.handler import serve_generate as _serve_generate

    monkeypatch.setattr(gateway_settings, "LLM_GATEWAY_AUTH_TOKEN", token)

    async def _serve_with_golden_pool(request, pool=None):
        # The app calls this with pool=None; force the golden pool.
        return await _serve_generate(request, pool=golden_pool)

    monkeypatch.setattr(app_module, "serve_generate", _serve_with_golden_pool)
    monkeypatch.setattr(app_module, "model_pool", golden_pool)

    http_client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_module.app),
        base_url="http://gateway.test",
        headers={"X-Gateway-Token": token},
    )
    transport = HTTPTransport(base_url="http://gateway.test", token=token, client=http_client)
    return transport, http_client


@pytest.fixture(params=["inprocess", "loopback", "http-asgi"])
async def golden_client(request, golden_pool, monkeypatch):
    """Every matrix/failure case runs 3×: in-process fidelity, wire fidelity
    (loopback), AND real HTTP (service app over ASGITransport). All three share
    the SAME ``golden_pool`` instance (pytest caches the fixture per test), so
    per-test candidate installs reach the client's pool.
    """
    http_client = None
    if request.param == "inprocess":
        transport = InProcessTransport(pool=golden_pool)
    elif request.param == "loopback":
        transport = LoopbackTransport(pool=golden_pool)
    else:  # http-asgi
        transport, http_client = _build_http_asgi_client(golden_pool, monkeypatch)
    try:
        yield LLMGatewayClient(transport=transport)
    finally:
        if http_client is not None:
            await http_client.aclose()
