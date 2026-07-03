"""HTTPTransport fault-taxonomy contract (P1.9).

Every row of the binding fault taxonomy is pinned here. App-routed rows serve
the REAL service app (``service.app``) over ``httpx.ASGITransport`` with the pool
stubbed at ``model_pool.generate_with_metadata`` (same seam as
tests/service/test_app.py), so the envelope is produced by the real
handler + FastAPI serialization. Transport-fault rows (connect/read/garbage)
use an ``httpx.MockTransport`` that raises/returns the fault directly.

Taxonomy row -> test name:
  200 + WireGeneration                -> test_success_returns_hydrated_generation
  503 + warming envelope              -> test_warming_503_maps_to_inventory_warming_error
  502 + exhausted envelope            -> test_exhausted_502_maps_to_all_models_exhausted
  502 + config envelope              -> test_config_error_502_maps_to_ai_configuration_error
  401                                 -> test_wrong_token_maps_to_gateway_unavailable
  connect error / DNS / refused       -> test_connect_error_maps_to_gateway_unavailable
  read timeout (request sent)         -> test_read_timeout_maps_to_gateway_timeout_no_retry
  5xx without parseable envelope       -> test_garbage_500_maps_to_gateway_unavailable
  can_generate transport fault        -> test_can_generate_false_on_transport_fault
"""

import httpx
import pytest
from pydantic import BaseModel

from llm_gateway import contract
from llm_gateway.client.transports import HTTPTransport
from llm_gateway.engine.model_pool_facade import model_pool
from llm_gateway.service import app as app_module
from llm_gateway.settings import gateway_settings

BASE_URL = "http://gateway.test"
TOKEN = "http-transport-secret"

# A minimal, valid WireGeneration envelope for transport-only (MockTransport) rows.
OK_ENVELOPE = {
    "status": "ok",
    "text": "hello",
    "parsed": None,
    "provider": "groq",
    "model": "llama-3.3-70b-versatile",
    "attempt": 1,
    "prompt_hash": "cafebabe",
    "schema_name": None,
    "feature_name": None,
    "duration_ms": 1.0,
}


class Answer(BaseModel):
    answer: str


def _make_generation(result: object) -> contract.ModelGeneration:
    return contract.ModelGeneration(
        result=result,
        provider="groq",
        model="llama-3.3-70b-versatile",
        attempt=1,
        prompt_hash="cafebabe",
        schema_name="Answer",
        feature_name="http-test",
        duration_ms=12.5,
    )


def _asgi_client(token: str | None = TOKEN) -> httpx.AsyncClient:
    """A client wired to the REAL service app via ASGITransport."""
    transport = httpx.ASGITransport(app=app_module.app)
    headers = {"X-Gateway-Token": token} if token is not None else {}
    return httpx.AsyncClient(transport=transport, base_url=BASE_URL, headers=headers)


def _mock_client(handler) -> httpx.AsyncClient:
    """A client whose transport raises/returns whatever ``handler`` produces."""
    return httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url=BASE_URL)


def _transport(client: httpx.AsyncClient) -> HTTPTransport:
    return HTTPTransport(base_url=BASE_URL, token=TOKEN, client=client)


# ── 200 + WireGeneration ───────────────────────────────────────────────────


async def test_success_returns_hydrated_generation(monkeypatch):
    monkeypatch.setattr(gateway_settings, "LLM_GATEWAY_AUTH_TOKEN", TOKEN)

    async def _gen(**_kwargs):
        return _make_generation({"answer": "42"})

    monkeypatch.setattr(model_pool, "generate_with_metadata", _gen)

    async with _asgi_client() as client:
        gen = await _transport(client).generate_with_metadata(
            contents="q", response_schema=Answer, feature_name="http-test"
        )

    assert isinstance(gen.result, Answer)
    assert gen.result.answer == "42"
    assert gen.provider == "groq"
    assert gen.model == "llama-3.3-70b-versatile"
    assert gen.schema_name == "Answer"
    assert gen.duration_ms == 12.5


async def test_success_returns_text_when_no_schema(monkeypatch):
    monkeypatch.setattr(gateway_settings, "LLM_GATEWAY_AUTH_TOKEN", TOKEN)

    async def _gen(**_kwargs):
        return _make_generation("plain answer")

    monkeypatch.setattr(model_pool, "generate_with_metadata", _gen)

    async with _asgi_client() as client:
        gen = await _transport(client).generate_with_metadata(
            contents="q", response_schema=None
        )

    assert gen.result == "plain answer"


# ── error envelopes (parsed BEFORE status code) ─────────────────────────────


async def test_warming_503_maps_to_inventory_warming_error(monkeypatch):
    monkeypatch.setattr(gateway_settings, "LLM_GATEWAY_AUTH_TOKEN", TOKEN)

    async def _warm(**_kwargs):
        raise contract.AIInventoryWarmingError(contract.INVENTORY_WARMING_MESSAGE)

    monkeypatch.setattr(model_pool, "generate_with_metadata", _warm)

    async with _asgi_client() as client:
        with pytest.raises(contract.AIInventoryWarmingError) as excinfo:
            await _transport(client).generate_with_metadata(
                contents="q", response_schema=None
            )

    # Defer semantics survive the wire: callers catching AllModelsExhaustedError
    # still catch this, and the sentinel message is byte-identical.
    assert isinstance(excinfo.value, contract.AllModelsExhaustedError)
    assert str(excinfo.value) == contract.INVENTORY_WARMING_MESSAGE


async def test_exhausted_502_maps_to_all_models_exhausted(monkeypatch):
    monkeypatch.setattr(gateway_settings, "LLM_GATEWAY_AUTH_TOKEN", TOKEN)

    async def _exhausted(**_kwargs):
        raise contract.AllModelsExhaustedError(contract.PROVIDER_EXHAUSTION_MESSAGE)

    monkeypatch.setattr(model_pool, "generate_with_metadata", _exhausted)

    async with _asgi_client() as client:
        with pytest.raises(contract.AllModelsExhaustedError) as excinfo:
            await _transport(client).generate_with_metadata(
                contents="q", response_schema=None
            )

    # Plain exhaustion, NOT the warming defer subclass.
    assert not isinstance(excinfo.value, contract.AIInventoryWarmingError)
    assert str(excinfo.value) == contract.PROVIDER_EXHAUSTION_MESSAGE


async def test_config_error_502_maps_to_ai_configuration_error(monkeypatch):
    monkeypatch.setattr(gateway_settings, "LLM_GATEWAY_AUTH_TOKEN", TOKEN)

    async def _config(**_kwargs):
        raise contract.AIConfigurationError(contract.NO_PROVIDER_KEYS_MESSAGE)

    monkeypatch.setattr(model_pool, "generate_with_metadata", _config)

    async with _asgi_client() as client:
        with pytest.raises(contract.AIConfigurationError) as excinfo:
            await _transport(client).generate_with_metadata(
                contents="q", response_schema=None
            )

    assert str(excinfo.value) == contract.NO_PROVIDER_KEYS_MESSAGE


# ── 401 ─────────────────────────────────────────────────────────────────────


async def test_wrong_token_maps_to_gateway_unavailable(monkeypatch):
    monkeypatch.setattr(gateway_settings, "LLM_GATEWAY_AUTH_TOKEN", TOKEN)

    async def _gen(**_kwargs):  # must never be reached
        raise AssertionError("pool reached despite auth rejection")

    monkeypatch.setattr(model_pool, "generate_with_metadata", _gen)

    async with _asgi_client(token="WRONG-TOKEN") as client:
        with pytest.raises(contract.GatewayUnavailableError) as excinfo:
            await _transport(client).generate_with_metadata(
                contents="q", response_schema=None
            )

    assert not isinstance(excinfo.value, contract.GatewayTimeoutError)
    assert "auth" in str(excinfo.value).lower()


# ── transport faults ────────────────────────────────────────────────────────


async def test_connect_error_maps_to_gateway_unavailable():
    def handler(_request):
        raise httpx.ConnectError("connection refused")

    async with _mock_client(handler) as client:
        with pytest.raises(contract.GatewayUnavailableError) as excinfo:
            await _transport(client).generate_with_metadata(
                contents="q", response_schema=None
            )

    assert not isinstance(excinfo.value, contract.GatewayTimeoutError)


async def test_read_timeout_maps_to_gateway_timeout_no_retry():
    calls = {"n": 0}

    def handler(_request):
        calls["n"] += 1
        raise httpx.ReadTimeout("read timed out")

    async with _mock_client(handler) as client:
        with pytest.raises(contract.GatewayTimeoutError) as excinfo:
            await _transport(client).generate_with_metadata(
                contents="q", response_schema=None
            )

    # A read timeout is a GatewayUnavailableError subclass (generic retry path)...
    assert isinstance(excinfo.value, contract.GatewayUnavailableError)
    # ...but generation is not idempotent, so there is NO auto-retry.
    assert calls["n"] == 1


async def test_garbage_500_maps_to_gateway_unavailable():
    def handler(_request):
        return httpx.Response(500, text="upstream boom <html>not json</html>")

    async with _mock_client(handler) as client:
        with pytest.raises(contract.GatewayUnavailableError) as excinfo:
            await _transport(client).generate_with_metadata(
                contents="q", response_schema=None
            )

    assert not isinstance(excinfo.value, contract.GatewayTimeoutError)


# ── per-call timeout override ────────────────────────────────────────────────


async def test_per_call_timeout_override_extends_read_timeout():
    seen: dict = {}

    def handler(request):
        seen["timeout"] = dict(request.extensions["timeout"])
        return httpx.Response(200, json=OK_ENVELOPE)

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url=BASE_URL,
        timeout=httpx.Timeout(connect=5.0, read=120.0, write=30.0, pool=5.0),
    )
    async with client:
        transport = _transport(client)
        await transport.generate_with_metadata(
            contents="q", response_schema=None, timeout_seconds=45.0
        )
        # Client read timeout is extended by a 30s grace over the per-call budget.
        assert seen["timeout"]["read"] == 75.0
        # Without an override, the client-level read timeout is used unchanged.
        await transport.generate_with_metadata(contents="q", response_schema=None)
        assert seen["timeout"]["read"] == 120.0


# ── can_generate (fail-closed gate) ─────────────────────────────────────────


async def test_can_generate_true_when_service_allows(monkeypatch):
    monkeypatch.setattr(gateway_settings, "LLM_GATEWAY_AUTH_TOKEN", TOKEN)

    async def _can(**_kwargs):
        return True

    monkeypatch.setattr(model_pool, "can_generate", _can)

    async with _asgi_client() as client:
        assert await _transport(client).can_generate(routing_profile="smart_search") is True


async def test_can_generate_false_on_transport_fault():
    def handler(_request):
        raise httpx.ConnectError("refused")

    async with _mock_client(handler) as client:
        assert await _transport(client).can_generate() is False


async def test_can_generate_false_on_auth_rejection(monkeypatch):
    monkeypatch.setattr(gateway_settings, "LLM_GATEWAY_AUTH_TOKEN", TOKEN)

    async with _asgi_client(token="WRONG-TOKEN") as client:
        assert await _transport(client).can_generate() is False


# ── HTTP no-ops ─────────────────────────────────────────────────────────────


async def test_warmup_models_is_noop_over_http():
    async with _mock_client(lambda _r: httpx.Response(500)) as client:
        assert await _transport(client).warmup_models() == {}


async def test_drain_background_persists_is_noop():
    async with _mock_client(lambda _r: httpx.Response(500)) as client:
        assert await _transport(client).drain_background_persists() is None


# ── owned-client construction (P1.11 shim) ──────────────────────────────────


async def test_owned_client_construction_defaults():
    """client=None builds a working AsyncClient with the documented timeout/header shape
    (the exact branch the P1.11 shim uses)."""
    transport = HTTPTransport(base_url="http://gateway.example", token="tok-1")
    client = transport._client
    try:
        assert str(client.base_url) == "http://gateway.example"
        assert client.headers["X-Gateway-Token"] == "tok-1"
        assert client.timeout.connect == 5.0
        assert client.timeout.read == 120.0
        assert client.timeout.write == 30.0
        assert client.timeout.pool == 5.0
    finally:
        await client.aclose()
