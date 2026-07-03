"""Wire-level compatibility with the OFFICIAL ``openai`` client (P2.5 exit gate).

This is the "2nd consumer works" acceptance for the whole extraction: instead of
hand-rolled ``httpx`` requests (that is ``test_openai_compat.py``'s job), we drive
``POST /v1/chat/completions`` with the real ``openai`` SDK over an in-process
``ASGITransport`` and assert the SDK round-trips non-stream, stream, and
``json_object`` responses and raises its TYPED errors on the 401/429 paths.

``openai`` is a TEST-ONLY optional dependency — it is deliberately NOT in
``requirements.lock`` (the gateway ships without it; only external SDK *callers*
need it). It is installed ad-hoc in the dev container for this session
(``docker exec ... pip install openai``); the ``importorskip`` below skips the
whole module cleanly anywhere it is absent.

Transport note: the sync ``OpenAI`` client wants a sync ``httpx.Client`` and
``ASGITransport`` is async, so the in-process harness uses ``AsyncOpenAI`` +
``httpx.AsyncClient(transport=ASGITransport(...))``. The standalone live smoke
(``backend/scripts/smoke_openai_endpoint.py``) uses the sync client over a real
socket instead.

Hermetic seams mirror ``test_openai_compat.py``: ``consumers.authenticate_bearer``
+ ``consumers._rate_bucket`` are stubbed (no DB / Redis) and
``model_pool.generate_with_metadata`` is a canned/capturing stub (no provider I/O).

CARRIED-FORWARD 429 DECISION (resolved here)
--------------------------------------------
The consumer rate-limit 429 is raised by the ``ConsumerAuth`` dependency as a
plain FastAPI ``HTTPException`` — body ``{"detail": ...}`` + a ``Retry-After``
header — NOT the OpenAI ``{"error": {...}}`` envelope the *engine* error paths
use. ``test_consumer_rate_limit_raises_rate_limit_error_and_honors_retry_after``
proves the official client keys ``openai.RateLimitError`` on the 429 STATUS (not
the body shape) and its built-in backoff retries on the ``Retry-After`` header,
so the ``{"detail"}`` shape is fine and is kept. See
``docs/llm-gateway-consumers.md`` and the P2 plan Task 2 outcome table.
"""

from __future__ import annotations

import inspect
import json
from contextlib import asynccontextmanager

import httpx
import pytest

openai = pytest.importorskip("openai")

from llm_gateway import contract
from llm_gateway.engine.model_pool_facade import model_pool
from llm_gateway.service import app as app_module
from llm_gateway.service import consumers

# The openai client requires a non-empty key; auth is stubbed so the value is
# arbitrary except in the wrong-key test (which stubs auth to reject it).
_STUB_KEY = "lgw_stubconsumerkey0000000000000"


# ── Harness ──────────────────────────────────────────────────────────────────────


@asynccontextmanager
async def _openai_client(*, api_key: str = _STUB_KEY, max_retries: int = 0):
    """Yield an ``AsyncOpenAI`` bound to the gateway app via in-process ASGI.

    ``max_retries=0`` by default so error-path tests fail fast; the 429-retry
    test opts into one retry to observe backoff honoring ``Retry-After``.
    """
    transport = httpx.ASGITransport(app=app_module.app)
    http_client = httpx.AsyncClient(transport=transport, base_url="http://gateway.test")
    client = openai.AsyncOpenAI(
        api_key=api_key,
        base_url="http://gateway.test/v1",
        http_client=http_client,
        max_retries=max_retries,
    )
    try:
        yield client
    finally:
        await client.close()
        await http_client.aclose()


class _AllowBucket:
    async def check_and_consume(self, lane, rpm_limit, rpd_limit, now_ms=None):
        return consumers.RateDecision(
            allowed=True, reason="", retry_after_ms=0, rpm_used=1, rpd_used=1
        )


class _CountingDenyBucket:
    """Always denies; counts calls so a client retry is observable.

    ``retry_after_ms=1000`` → ``Retry-After: 1``; openai's
    ``_calculate_retry_timeout`` returns a server ``retry-after`` verbatim when
    it is in ``(0, 60]`` (no jitter), so a single retry sleeps exactly ~1s.
    """

    def __init__(self, retry_after_ms: int = 1000):
        self.calls = 0
        self._retry_after_ms = retry_after_ms

    async def check_and_consume(self, lane, rpm_limit, rpd_limit, now_ms=None):
        self.calls += 1
        return consumers.RateDecision(
            allowed=False,
            reason="rpm",
            retry_after_ms=self._retry_after_ms,
            rpm_used=rpm_limit,
            rpd_used=rpd_limit,
        )


def _pass_auth(monkeypatch, *, bucket=None):
    consumer = consumers.Consumer(
        id="consumer-1", name="acme", rpm_limit=100, rpd_limit=1000, enabled=True
    )

    async def _fake_authenticate(token):
        return consumer

    monkeypatch.setattr(consumers, "authenticate_bearer", _fake_authenticate)
    monkeypatch.setattr(consumers, "_rate_bucket", lambda: bucket or _AllowBucket())
    return consumer


def _reject_auth(monkeypatch):
    """Stub auth so any presented key resolves to no consumer (→ 401)."""

    async def _fake_authenticate(token):
        return None

    monkeypatch.setattr(consumers, "authenticate_bearer", _fake_authenticate)
    monkeypatch.setattr(consumers, "_rate_bucket", lambda: _AllowBucket())


def _stub_generation(monkeypatch, *, result, provider="gemini", model="gemini-2.5-flash",
                     prompt_hash="clientcompat00001", schema_name=None):
    generation = contract.ModelGeneration(
        result=result,
        provider=provider,
        model=model,
        attempt=1,
        prompt_hash=prompt_hash,
        schema_name=schema_name,
        feature_name="openai_compat",
        duration_ms=12.0,
    )

    async def _gen(**kwargs):
        return generation

    monkeypatch.setattr(model_pool, "generate_with_metadata", _gen)


# ── Non-streaming ────────────────────────────────────────────────────────────────


async def test_openai_client_non_stream_round_trip(monkeypatch):
    _pass_auth(monkeypatch)
    _stub_generation(monkeypatch, result="Hi there!")

    async with _openai_client() as client:
        completion = await client.chat.completions.create(
            model="auto",
            messages=[{"role": "user", "content": "Hello"}],
        )

    # The SDK parsed our body into its own ChatCompletion model with no errors.
    assert completion.object == "chat.completion"
    assert completion.id.startswith("chatcmpl-")
    assert completion.model == "gemini/gemini-2.5-flash"
    assert completion.choices[0].finish_reason == "stop"
    assert completion.choices[0].message.role == "assistant"
    assert completion.choices[0].message.content == "Hi there!"
    # usage is present + parseable by the SDK (values are estimated server-side).
    assert completion.usage.total_tokens == (
        completion.usage.prompt_tokens + completion.usage.completion_tokens
    )


async def test_openai_client_sees_attribution_headers(monkeypatch):
    _pass_auth(monkeypatch)
    _stub_generation(monkeypatch, result="Hi there!", provider="gemini", model="gemini-2.5-flash")

    async with _openai_client() as client:
        raw = await client.chat.completions.with_raw_response.create(
            model="auto",
            messages=[{"role": "user", "content": "Hello"}],
        )
        # A real client can read the gateway's provider/model attribution headers.
        assert raw.headers["x-llm-gateway-provider"] == "gemini"
        assert raw.headers["x-llm-gateway-model"] == "gemini-2.5-flash"
        parsed = raw.parse()
        if inspect.isawaitable(parsed):
            parsed = await parsed
        assert parsed.choices[0].message.content == "Hi there!"


async def test_openai_client_json_object_round_trip(monkeypatch):
    _pass_auth(monkeypatch)
    payload = {"city": "Paris", "temp_c": 21}
    # json_object mode → engine returns a JSON *string* (second-class path).
    _stub_generation(monkeypatch, result=json.dumps(payload))

    async with _openai_client() as client:
        completion = await client.chat.completions.create(
            model="auto",
            messages=[{"role": "user", "content": "weather as json"}],
            response_format={"type": "json_object"},
        )

    content = completion.choices[0].message.content
    assert json.loads(content) == payload


# ── Streaming ────────────────────────────────────────────────────────────────────


async def test_openai_client_stream_reassembles_content(monkeypatch):
    _pass_auth(monkeypatch)
    # Long enough to force multiple <=512-char content chunks (server-side split).
    text = "".join(str(i % 10) for i in range(1300))
    _stub_generation(monkeypatch, result=text)

    pieces: list[str] = []
    roles: list[str] = []
    finish_reasons: list[str | None] = []
    async with _openai_client() as client:
        stream = await client.chat.completions.create(
            model="auto",
            messages=[{"role": "user", "content": "count"}],
            stream=True,
        )
        async for chunk in stream:
            assert chunk.object == "chat.completion.chunk"
            delta = chunk.choices[0].delta
            if delta.role:
                roles.append(delta.role)
            if delta.content:
                pieces.append(delta.content)
            finish_reasons.append(chunk.choices[0].finish_reason)

    assert roles == ["assistant"]  # exactly one role-priming chunk
    assert "".join(pieces) == text  # reassembled content is lossless
    assert finish_reasons[-1] == "stop"  # terminal chunk carries the stop
    assert all(fr is None for fr in finish_reasons[:-1])


async def test_openai_client_stream_json_object_reassembles(monkeypatch):
    _pass_auth(monkeypatch)
    payload = {"ok": True, "items": [1, 2, 3]}
    _stub_generation(monkeypatch, result=json.dumps(payload))

    pieces: list[str] = []
    async with _openai_client() as client:
        stream = await client.chat.completions.create(
            model="auto",
            messages=[{"role": "user", "content": "json please"}],
            response_format={"type": "json_object"},
            stream=True,
        )
        async for chunk in stream:
            delta = chunk.choices[0].delta
            if delta.content:
                pieces.append(delta.content)

    assert json.loads("".join(pieces)) == payload


# ── Typed errors ─────────────────────────────────────────────────────────────────


async def test_consumer_rate_limit_raises_rate_limit_error_and_honors_retry_after(monkeypatch):
    """CARRIED-FORWARD DECISION evidence.

    The consumer-429 body is FastAPI ``{"detail": ...}`` (not the OpenAI
    ``{"error": {...}}`` envelope). Drive it through the REAL client with one
    retry allowed: the SDK still raises ``openai.RateLimitError`` (it keys on the
    429 STATUS), exposes the ``Retry-After`` header its backoff consumes, and
    actually retries (bucket consulted twice) — so the ``{"detail"}`` shape is
    fully compatible and is kept as-is.
    """
    bucket = _CountingDenyBucket(retry_after_ms=1000)  # → Retry-After: 1
    _pass_auth(monkeypatch, bucket=bucket)

    async def _never(**_kwargs):
        raise AssertionError("provider work must not run when the consumer is throttled")

    monkeypatch.setattr(model_pool, "generate_with_metadata", _never)

    async with _openai_client(max_retries=1) as client:
        with pytest.raises(openai.RateLimitError) as exc_info:
            await client.chat.completions.create(
                model="auto",
                messages=[{"role": "user", "content": "hi"}],
            )

    err = exc_info.value
    assert err.status_code == 429
    assert err.response.headers.get("retry-after") == "1"
    # 1 initial admission check + 1 retry after honoring Retry-After.
    assert bucket.calls == 2


async def test_wrong_key_raises_authentication_error(monkeypatch):
    _reject_auth(monkeypatch)

    async with _openai_client(api_key="lgw_wrongkey00000000000000000000") as client:
        with pytest.raises(openai.AuthenticationError) as exc_info:
            await client.chat.completions.create(
                model="auto",
                messages=[{"role": "user", "content": "hi"}],
            )

    assert exc_info.value.status_code == 401
