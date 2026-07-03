"""Request-tier FastAPI app: auth, health/readiness, and the generate envelope.

ASGITransport tests need neither Redis nor a DB — the pool and readiness getter
are monkeypatched at their call sites.
"""

import httpx
import pytest

from llm_gateway import contract
from llm_gateway.engine import inventory_readiness
from llm_gateway.engine.model_pool_facade import model_pool
from llm_gateway.service import app as app_module
from llm_gateway.settings import gateway_settings


def _client() -> httpx.AsyncClient:
    transport = httpx.ASGITransport(app=app_module.app)
    return httpx.AsyncClient(transport=transport, base_url="http://gateway.test")


async def test_healthz_returns_200_without_token():
    async with _client() as client:
        resp = await client.get("/healthz")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


async def test_generate_requires_token(monkeypatch):
    # With a token configured, a request missing X-Gateway-Token is rejected.
    monkeypatch.setattr(gateway_settings, "LLM_GATEWAY_AUTH_TOKEN", "shared-secret")
    async with _client() as client:
        resp = await client.post("/v1/generate", json={"contents": "hello"})
    assert resp.status_code == 401


async def test_generate_401_not_500_for_non_ascii_token_header(monkeypatch):
    # ASGI decodes header bytes as latin-1, so a raw high byte (0xff) in the
    # token header becomes a non-ASCII `str`. secrets.compare_digest(str, str)
    # requires ASCII-only strings and raises TypeError for anything else --
    # today that escapes require_gateway_token uncaught and becomes a generic
    # 500 instead of a 401 (attacker-triggerable with a single bad byte).
    # raise_app_exceptions=False makes this test observe the actual response
    # sent on the wire (real uvicorn behavior) instead of the exception
    # Starlette's ServerErrorMiddleware re-raises for visibility.
    monkeypatch.setattr(gateway_settings, "LLM_GATEWAY_AUTH_TOKEN", "shared-secret")
    transport = httpx.ASGITransport(app=app_module.app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://gateway.test") as client:
        resp = await client.post(
            "/v1/generate",
            json={"contents": "hello"},
            headers=[(b"X-Gateway-Token", b"secret-\xff")],
        )
    assert resp.status_code == 401


async def test_readyz_503_when_warming(monkeypatch):
    async def _warming():
        return {"state": "warming", "message": "AI provider inventory is warming."}

    monkeypatch.setattr(inventory_readiness, "get_ai_inventory_bootstrap_status", _warming)
    async with _client() as client:
        resp = await client.get("/readyz")
    assert resp.status_code == 503
    assert resp.json()["status"] == "warming"


async def test_readyz_200_when_ready(monkeypatch):
    async def _ready():
        return {"state": "ready", "message": "AI provider inventory is ready."}

    monkeypatch.setattr(inventory_readiness, "get_ai_inventory_bootstrap_status", _ready)
    async with _client() as client:
        resp = await client.get("/readyz")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ready"


async def test_generate_success_returns_ok_envelope_with_parsed_result(monkeypatch):
    # Pins the exact success-path shape P1.9's HTTPTransport branches on
    # (rehydrate() in src/llm_gateway/client/transports.py): status "ok",
    # `parsed` populated (schema was requested -> non-str result), and the
    # provider/model metadata carried through untouched.
    monkeypatch.setattr(gateway_settings, "LLM_GATEWAY_AUTH_TOKEN", "")
    monkeypatch.setattr(gateway_settings, "ENVIRONMENT", "development")

    generation = contract.ModelGeneration(
        result={"answer": "42"},
        provider="gemini",
        model="gemini-2.5-flash",
        attempt=1,
        prompt_hash="deadbeef",
        schema_name="AnswerSchema",
        feature_name="test-feature",
        duration_ms=123.4,
    )

    async def _generate(**_kwargs):
        return generation

    monkeypatch.setattr(model_pool, "generate_with_metadata", _generate)

    async with _client() as client:
        resp = await client.post("/v1/generate", json={"contents": "hello"})

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["parsed"] == {"answer": "42"}
    assert body["text"] is None
    assert body["provider"] == "gemini"
    assert body["model"] == "gemini-2.5-flash"


async def test_generate_warming_returns_503_wire_error_envelope(monkeypatch):
    # No token configured + development ENVIRONMENT => auth is a no-op, so this
    # test isolates the warming -> 503 + envelope status contract.
    monkeypatch.setattr(gateway_settings, "LLM_GATEWAY_AUTH_TOKEN", "")
    monkeypatch.setattr(gateway_settings, "ENVIRONMENT", "development")

    async def _raise_warming(**_kwargs):
        raise contract.AIInventoryWarmingError("AI provider inventory is warming.")

    monkeypatch.setattr(model_pool, "generate_with_metadata", _raise_warming)

    async with _client() as client:
        resp = await client.post("/v1/generate", json={"contents": "hello"})

    assert resp.status_code == 503
    body = resp.json()
    assert body["status"] == "error"
    assert body["error_type"] == "AIInventoryWarmingError"
    assert "warming" in body["message"].lower()


async def test_generate_exhausted_returns_502_wire_error_envelope(monkeypatch):
    monkeypatch.setattr(gateway_settings, "LLM_GATEWAY_AUTH_TOKEN", "")
    monkeypatch.setattr(gateway_settings, "ENVIRONMENT", "development")

    async def _raise_exhausted(**_kwargs):
        raise contract.AllModelsExhaustedError(
            "No AI models available across any configured provider"
        )

    monkeypatch.setattr(model_pool, "generate_with_metadata", _raise_exhausted)

    async with _client() as client:
        resp = await client.post("/v1/generate", json={"contents": "hello"})

    assert resp.status_code == 502
    body = resp.json()
    assert body["status"] == "error"
    assert body["error_type"] == "AllModelsExhaustedError"


@pytest.mark.parametrize("environment", ["production", "staging", "test"])
async def test_generate_500_when_token_unset_in_non_development(monkeypatch, environment):
    monkeypatch.setattr(gateway_settings, "LLM_GATEWAY_AUTH_TOKEN", "")
    monkeypatch.setattr(gateway_settings, "ENVIRONMENT", environment)
    async with _client() as client:
        resp = await client.post("/v1/generate", json={"contents": "hello"})
    assert resp.status_code == 500


@pytest.mark.parametrize("environment", ["production", "staging", "test"])
async def test_generate_500_when_token_is_placeholder_in_non_development(monkeypatch, environment):
    # .env.production.example ships LLM_GATEWAY_AUTH_TOKEN as this exact value.
    # It is non-empty but publicly known, so it must not silently authenticate a
    # non-development deploy that forgot to replace it (same fail-closed
    # contract as the unset case above).
    monkeypatch.setattr(
        gateway_settings,
        "LLM_GATEWAY_AUTH_TOKEN",
        "replace-with-a-strong-random-gateway-token",
    )
    monkeypatch.setattr(gateway_settings, "ENVIRONMENT", environment)
    async with _client() as client:
        resp = await client.post("/v1/generate", json={"contents": "hello"})
    assert resp.status_code == 500


async def test_generate_real_token_still_authenticates_in_production(monkeypatch):
    # Guards against an overly broad placeholder check: a normal,
    # non-placeholder token must still authenticate successfully in a
    # non-development environment.
    monkeypatch.setattr(gateway_settings, "LLM_GATEWAY_AUTH_TOKEN", "a-real-strong-random-token")
    monkeypatch.setattr(gateway_settings, "ENVIRONMENT", "production")

    generation = contract.ModelGeneration(
        result={"answer": "42"},
        provider="gemini",
        model="gemini-2.5-flash",
        attempt=1,
        prompt_hash="deadbeef",
        schema_name="AnswerSchema",
        feature_name="test-feature",
        duration_ms=123.4,
    )

    async def _generate(**_kwargs):
        return generation

    monkeypatch.setattr(model_pool, "generate_with_metadata", _generate)

    async with _client() as client:
        resp = await client.post(
            "/v1/generate",
            json={"contents": "hello"},
            headers={"X-Gateway-Token": "a-real-strong-random-token"},
        )
    assert resp.status_code == 200


async def test_lifespan_drains_pool_on_shutdown(monkeypatch):
    """Shutdown must flush the engine pool's fire-and-forget durable-state writes."""
    drained = {"called": False}

    async def fake_drain():
        drained["called"] = True

    # Patch the model_pool the lifespan references
    monkeypatch.setattr(app_module.model_pool, "drain_background_persists", fake_drain)

    async with app_module.lifespan(app_module.app):
        pass

    assert drained["called"], "lifespan shutdown must await model_pool.drain_background_persists()"
