"""Prometheus metrics (P2.4): counters/histograms/gauges + the /metrics surface.

Hermetic throughout: no real Redis, no real provider I/O. Assertions are
DELTAS via ``metrics.REGISTRY.get_sample_value`` (before/after), not absolute
values -- metrics.py's Counters/Histograms/Gauges live on a private
module-level registry that persists for the whole test session, so values
accumulate across every test in this module (and every other test file that
happens to exercise serve_generate/admission). Deltas make that harmless.
"""

import math
from unittest.mock import MagicMock

import httpx
import pytest
import redis.exceptions

from llm_gateway import contract
from llm_gateway.admission.controller import AdmissionController
from llm_gateway.engine.model_pool_facade import model_pool
from llm_gateway.engine.response_parsing import OutputValidationError
from llm_gateway.service import app as app_module
from llm_gateway.service import consumers, metrics
from llm_gateway.service.handler import serve_generate
from llm_gateway.settings import gateway_settings
from llm_gateway.wire import GenerateRequest, WireError

# ── Harness ────────────────────────────────────────────────────────────────────


def _client() -> httpx.AsyncClient:
    transport = httpx.ASGITransport(app=app_module.app)
    return httpx.AsyncClient(transport=transport, base_url="http://gateway.test")


def _sample(name: str, **labels) -> float:
    return metrics.REGISTRY.get_sample_value(name, labels) or 0.0


class _AllowBucket:
    async def check_and_consume(self, lane, rpm_limit, rpd_limit, now_ms=None):
        return consumers.RateDecision(allowed=True, reason="", retry_after_ms=0, rpm_used=1, rpd_used=1)


def _pass_consumer_auth(monkeypatch, *, name="acme"):
    consumer = consumers.Consumer(
        id="consumer-1", name=name, rpm_limit=100, rpd_limit=1000, enabled=True
    )

    async def _fake_authenticate(token):
        return consumer

    monkeypatch.setattr(consumers, "authenticate_bearer", _fake_authenticate)
    monkeypatch.setattr(consumers, "_rate_bucket", lambda: _AllowBucket())
    return consumer


# ── requests_total / duration / fallback_rank / tokens / cost (success) ──────────


async def test_success_records_outcome_duration_rank_tokens_and_cost(monkeypatch):
    monkeypatch.setattr(gateway_settings, "LLM_GATEWAY_AUTH_TOKEN", "")
    monkeypatch.setattr(gateway_settings, "ENVIRONMENT", "development")

    generation = contract.ModelGeneration(
        result="a" * 40,
        provider="gemini",
        model="gemini-2.5-flash",
        attempt=1,
        prompt_hash="deadbeef",
        schema_name=None,
        feature_name="test",
        duration_ms=250.0,
        fallback_rank=2,
    )

    async def _generate(**_kwargs):
        return generation

    monkeypatch.setattr(model_pool, "generate_with_metadata", _generate)

    labels = dict(consumer="primary-app", provider="gemini", model="gemini-2.5-flash", outcome="ok")
    before_requests = _sample("llm_gateway_requests_total", **labels)
    before_duration_count = _sample("llm_gateway_request_duration_seconds_count", provider="gemini")
    before_duration_sum = _sample("llm_gateway_request_duration_seconds_sum", provider="gemini")
    before_rank_count = _sample("llm_gateway_fallback_rank_count")
    before_tokens = _sample("llm_gateway_estimated_tokens_total", consumer="primary-app", provider="gemini")
    before_cost = _sample("llm_gateway_cost_avoided_usd_total", provider="gemini")

    contents = "hello " * 10  # 60 chars
    async with _client() as client:
        resp = await client.post("/v1/generate", json={"contents": contents})
    assert resp.status_code == 200

    assert _sample("llm_gateway_requests_total", **labels) - before_requests == 1

    after_duration_count = _sample("llm_gateway_request_duration_seconds_count", provider="gemini")
    assert after_duration_count - before_duration_count == 1
    after_duration_sum = _sample("llm_gateway_request_duration_seconds_sum", provider="gemini")
    assert after_duration_sum - before_duration_sum == pytest.approx(0.25)  # 250ms

    after_rank_count = _sample("llm_gateway_fallback_rank_count")
    assert after_rank_count - before_rank_count == 1

    expected_tokens = math.ceil(len(contents) / 4) + math.ceil(len(generation.result) / 4)
    after_tokens = _sample("llm_gateway_estimated_tokens_total", consumer="primary-app", provider="gemini")
    assert after_tokens - before_tokens == expected_tokens

    expected_rate = metrics._MODEL_RATES_PER_1K_USD.get("gemini-2.5-flash", metrics.DEFAULT_RATE)
    after_cost = _sample("llm_gateway_cost_avoided_usd_total", provider="gemini")
    assert after_cost - before_cost == pytest.approx(expected_tokens / 1000.0 * expected_rate)


async def test_openai_compat_path_labels_consumer_by_name_not_primary_app(monkeypatch):
    _pass_consumer_auth(monkeypatch, name="acme")

    generation = contract.ModelGeneration(
        result="hi", provider="groq", model="llama-3.3-70b-versatile", attempt=1,
        prompt_hash="abc", schema_name=None, feature_name="openai_compat", duration_ms=10.0,
    )

    async def _generate(**_kwargs):
        return generation

    monkeypatch.setattr(model_pool, "generate_with_metadata", _generate)

    ok_labels = dict(consumer="acme", provider="groq", model="llama-3.3-70b-versatile", outcome="ok")
    primary_app_labels = dict(ok_labels, consumer=metrics.SDK_CONSUMER_LABEL)
    before_acme = _sample("llm_gateway_requests_total", **ok_labels)
    before_primary_app = _sample("llm_gateway_requests_total", **primary_app_labels)

    async with _client() as client:
        resp = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer lgw_testtoken"},
            json={"messages": [{"role": "user", "content": "hi"}]},
        )
    assert resp.status_code == 200

    # The OpenAI-compat request is labeled by the authenticated consumer's
    # name, never by the SDK path's "primary-app" sentinel.
    assert _sample("llm_gateway_requests_total", **ok_labels) - before_acme == 1
    assert _sample("llm_gateway_requests_total", **primary_app_labels) - before_primary_app == 0


# ── Error outcomes ────────────────────────────────────────────────────────────


async def test_exhausted_outcome_uses_unattributed_provider_and_model(monkeypatch):
    monkeypatch.setattr(gateway_settings, "LLM_GATEWAY_AUTH_TOKEN", "")
    monkeypatch.setattr(gateway_settings, "ENVIRONMENT", "development")

    async def _raise_exhausted(**_kwargs):
        raise contract.AllModelsExhaustedError("no models")

    monkeypatch.setattr(model_pool, "generate_with_metadata", _raise_exhausted)

    labels = dict(
        consumer="primary-app", provider=metrics.UNATTRIBUTED,
        model=metrics.UNATTRIBUTED, outcome="exhausted",
    )
    before = _sample("llm_gateway_requests_total", **labels)

    async with _client() as client:
        resp = await client.post("/v1/generate", json={"contents": "hello"})
    assert resp.status_code == 502

    assert _sample("llm_gateway_requests_total", **labels) - before == 1


async def test_warming_outcome_labeled(monkeypatch):
    monkeypatch.setattr(gateway_settings, "LLM_GATEWAY_AUTH_TOKEN", "")
    monkeypatch.setattr(gateway_settings, "ENVIRONMENT", "development")

    async def _raise_warming(**_kwargs):
        raise contract.AIInventoryWarmingError("warming")

    monkeypatch.setattr(model_pool, "generate_with_metadata", _raise_warming)

    labels = dict(
        consumer="primary-app", provider=metrics.UNATTRIBUTED,
        model=metrics.UNATTRIBUTED, outcome="warming",
    )
    before = _sample("llm_gateway_requests_total", **labels)

    async with _client() as client:
        resp = await client.post("/v1/generate", json={"contents": "hello"})
    assert resp.status_code == 503

    assert _sample("llm_gateway_requests_total", **labels) - before == 1


async def test_config_error_outcome_labeled(monkeypatch):
    monkeypatch.setattr(gateway_settings, "LLM_GATEWAY_AUTH_TOKEN", "")
    monkeypatch.setattr(gateway_settings, "ENVIRONMENT", "development")

    async def _raise_config_error(**_kwargs):
        raise contract.AIConfigurationError("no keys configured")

    monkeypatch.setattr(model_pool, "generate_with_metadata", _raise_config_error)

    labels = dict(
        consumer="primary-app", provider=metrics.UNATTRIBUTED,
        model=metrics.UNATTRIBUTED, outcome="config_error",
    )
    before = _sample("llm_gateway_requests_total", **labels)

    async with _client() as client:
        resp = await client.post("/v1/generate", json={"contents": "hello"})
    assert resp.status_code == 502

    assert _sample("llm_gateway_requests_total", **labels) - before == 1


async def test_output_validation_error_maps_to_validation_error_outcome():
    """handler.serve_generate is exercised directly with a stub pool: the real
    facade internally absorbs OutputValidationError per-candidate (it never
    escapes generate_with_metadata today), so this pins the wire contract's
    reserved "OutputValidationError" error_type / "validation_error" outcome
    end-to-end at the handler boundary, independent of whether/when the
    engine ever surfaces it that far."""
    labels = dict(
        consumer=metrics.SDK_CONSUMER_LABEL, provider=metrics.UNATTRIBUTED,
        model=metrics.UNATTRIBUTED, outcome="validation_error",
    )
    before = _sample("llm_gateway_requests_total", **labels)

    class _StubPool:
        async def generate_with_metadata(self, **_kwargs):
            raise OutputValidationError("bad output")

    outcome = await serve_generate(GenerateRequest(contents="hi"), pool=_StubPool())

    assert isinstance(outcome, WireError)
    assert outcome.error_type == "OutputValidationError"
    assert _sample("llm_gateway_requests_total", **labels) - before == 1


# ── Fail-open instrumentation ─────────────────────────────────────────────────


async def test_metrics_failure_does_not_break_successful_generation(monkeypatch):
    generation = contract.ModelGeneration(
        result="ok", provider="gemini", model="gemini-2.5-flash", attempt=1,
        prompt_hash="x", schema_name=None, feature_name=None, duration_ms=1.0,
    )

    class _StubPool:
        async def generate_with_metadata(self, **_kwargs):
            return generation

    def _boom(*_a, **_k):
        raise RuntimeError("metrics exploded")

    monkeypatch.setattr(metrics.requests_total, "labels", _boom)

    outcome = await serve_generate(GenerateRequest(contents="hi"), pool=_StubPool())

    assert outcome.provider == "gemini"
    assert outcome.text == "ok"


# ── Admission controller: denials + breaker gauge ────────────────────────────


async def test_admit_denial_increments_admission_denials_total(monkeypatch):
    controller = AdmissionController(gateway_settings, MagicMock())

    async def _boom(lane, rpm, rpd, now_ms=None):
        raise redis.exceptions.ConnectionError("boom")

    monkeypatch.setattr(controller._rate, "check_and_consume", _boom)

    before = _sample("llm_gateway_admission_denials_total", provider="groq", reason="lease")

    first = await controller.admit("groq", None)
    assert first.allowed  # local fallback grants the first permit

    second = await controller.admit("groq", None)
    assert not second.allowed  # concurrency-1 clamp denies the second (local_concurrency -> lease)

    assert _sample("llm_gateway_admission_denials_total", provider="groq", reason="lease") - before == 1


async def test_admission_denial_metrics_failure_does_not_break_admit_decision(monkeypatch):
    """Fix round 1: _observe_admission's own metrics call must fail open --
    admit()'s try/except only catches _REDIS_FAULTS, so an unguarded
    admission_denials_total.labels() exception would otherwise escape admit()
    and 500 a generation."""
    controller = AdmissionController(gateway_settings, MagicMock())

    async def _boom(lane, rpm, rpd, now_ms=None):
        raise redis.exceptions.ConnectionError("boom")

    monkeypatch.setattr(controller._rate, "check_and_consume", _boom)

    def _labels_boom(*_a, **_k):
        raise RuntimeError("metrics exploded")

    monkeypatch.setattr(metrics.admission_denials_total, "labels", _labels_boom)

    first = await controller.admit("groq", None)
    assert first.allowed  # local fallback grants the first permit

    second = await controller.admit("groq", None)  # must not raise
    assert not second.allowed  # concurrency-1 clamp still denies (deny outcome intact)
    assert second.reason == "local_concurrency"


async def test_blocked_lane_records_breaker_denial_and_sets_gauge(monkeypatch):
    controller = AdmissionController(gateway_settings, MagicMock())

    async def _fake_blocked_lanes(lanes):
        return {"gemini"}

    monkeypatch.setattr(controller._breaker, "blocked_lanes", _fake_blocked_lanes)

    before = _sample("llm_gateway_admission_denials_total", provider="gemini", reason="breaker")

    blocked = await controller.blocked(["gemini", "groq"])

    assert blocked == {"gemini"}
    assert _sample("llm_gateway_admission_denials_total", provider="gemini", reason="breaker") - before == 1
    assert _sample("llm_gateway_breaker_open", provider="gemini") == 1
    assert _sample("llm_gateway_breaker_open", provider="groq") == 0


# ── /metrics endpoint: token gating + content ────────────────────────────────


async def test_metrics_endpoint_open_when_token_unset(monkeypatch):
    monkeypatch.delenv("METRICS_TOKEN", raising=False)
    monkeypatch.setattr(gateway_settings, "METRICS_TOKEN", "")

    async with _client() as client:
        resp = await client.get("/metrics")

    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/plain")
    assert b"llm_gateway_requests_total" in resp.content


async def test_metrics_endpoint_requires_token_when_configured(monkeypatch):
    monkeypatch.delenv("METRICS_TOKEN", raising=False)
    monkeypatch.setattr(gateway_settings, "METRICS_TOKEN", "s3cret-metrics")

    async with _client() as client:
        resp_missing = await client.get("/metrics")
        resp_wrong = await client.get("/metrics", headers={"x-metrics-token": "nope"})
        resp_right = await client.get("/metrics", headers={"x-metrics-token": "s3cret-metrics"})

    assert resp_missing.status_code == 401
    assert resp_wrong.status_code == 401
    assert resp_right.status_code == 200


async def test_metrics_endpoint_accepts_bearer_token(monkeypatch):
    monkeypatch.delenv("METRICS_TOKEN", raising=False)
    monkeypatch.setattr(gateway_settings, "METRICS_TOKEN", "s3cret-metrics")

    async with _client() as client:
        resp = await client.get(
            "/metrics", headers={"Authorization": "Bearer s3cret-metrics"}
        )

    assert resp.status_code == 200


async def test_metrics_endpoint_reads_env_override_over_settings(monkeypatch):
    """Precedence match with src/main.py's gate: an explicit runtime env var
    wins over the pydantic-settings value."""
    monkeypatch.setattr(gateway_settings, "METRICS_TOKEN", "from-settings")
    monkeypatch.setenv("METRICS_TOKEN", "from-env")

    async with _client() as client:
        resp_settings_token = await client.get(
            "/metrics", headers={"x-metrics-token": "from-settings"}
        )
        resp_env_token = await client.get(
            "/metrics", headers={"x-metrics-token": "from-env"}
        )

    assert resp_settings_token.status_code == 401
    assert resp_env_token.status_code == 200


# ── Pure unit tests: token/cost math ──────────────────────────────────────────


def test_estimate_tokens_matches_openai_compat_formula():
    from llm_gateway.service.openai_compat import _estimated_tokens

    assert metrics.estimate_tokens("Hello world", "Hi!") == (
        _estimated_tokens("Hello world") + _estimated_tokens("Hi!")
    )


def test_estimate_tokens_handles_non_string_completion():
    parsed = {"answer": 42}
    import json

    assert metrics.estimate_tokens("prompt text", parsed) == (
        math.ceil(len("prompt text") / 4) + math.ceil(len(json.dumps(parsed)) / 4)
    )


def test_cost_avoided_usd_uses_rate_card_and_default():
    tokens = 1000
    assert metrics.cost_avoided_usd("gemini-2.5-flash", tokens) == pytest.approx(
        metrics._MODEL_RATES_PER_1K_USD["gemini-2.5-flash"]
    )
    assert metrics.cost_avoided_usd("some-unknown-model-xyz", tokens) == pytest.approx(
        metrics.DEFAULT_RATE
    )


def test_render_latest_returns_prometheus_text_with_gateway_metrics():
    body = metrics.render_latest()
    assert isinstance(body, bytes)
    assert b"llm_gateway_requests_total" in body
    assert b"llm_gateway_breaker_open" in body
