"""ASGITransport tests for the service-side admin surface.

Mirrors test_app.py's seam: the engine pool / model_registry are monkeypatched
at their call sites, so these need neither Redis nor a DB. Auth is enforced
router-wide; happy-path tests run in development with no token configured (a
no-op), and a dedicated test pins the 401.
"""

import asyncio
from unittest.mock import AsyncMock

import httpx

from llm_gateway.engine.model_pool_facade import model_pool
from llm_gateway.engine.model_registry import model_registry
from llm_gateway.service import admin_routes
from llm_gateway.service import app as app_module
from llm_gateway.settings import gateway_settings


def _client() -> httpx.AsyncClient:
    transport = httpx.ASGITransport(app=app_module.app)
    return httpx.AsyncClient(transport=transport, base_url="http://gateway.test")


def _dev(monkeypatch) -> None:
    monkeypatch.setattr(gateway_settings, "LLM_GATEWAY_AUTH_TOKEN", "")
    monkeypatch.setattr(gateway_settings, "ENVIRONMENT", "development")


async def test_admin_requires_gateway_token(monkeypatch):
    monkeypatch.setattr(gateway_settings, "LLM_GATEWAY_AUTH_TOKEN", "shared-secret")
    async with _client() as client:
        resp = await client.get("/admin/ai-health")
    assert resp.status_code == 401


async def test_ai_health_happy_path(monkeypatch):
    _dev(monkeypatch)

    async def _health(_redis=None):
        return [{"name": "gemini", "is_available": True}]

    monkeypatch.setattr(model_pool, "get_shared_health", _health)
    async with _client() as client:
        resp = await client.get("/admin/ai-health")
    assert resp.status_code == 200
    assert resp.json() == [{"name": "gemini", "is_available": True}]


async def test_routing_preview_body_passthrough(monkeypatch):
    _dev(monkeypatch)
    captured: dict = {}

    async def _preview(**kwargs):
        captured.update(kwargs)
        return {"routing_profile": kwargs["routing_profile"], "candidates": []}

    monkeypatch.setattr(model_pool, "routing_preview", _preview)
    async with _client() as client:
        resp = await client.post(
            "/admin/ai-provider-inventory/routing-preview",
            json={
                "routing_profile": "smart_search",
                "required_capabilities": ["json"],
                "limit": 5,
            },
        )
    assert resp.status_code == 200
    assert resp.json()["routing_profile"] == "smart_search"
    assert captured["routing_profile"] == "smart_search"
    assert captured["required_capabilities"] == {"json"}
    assert captured["limit"] == 5


async def test_disable_enable_roundtrip_calls_public_persist(monkeypatch):
    _dev(monkeypatch)
    persist_calls = {"n": 0}
    disabled: list = []
    enabled: list = []

    monkeypatch.setattr(model_pool, "disable_provider", lambda *a, **k: disabled.append((a, k)))
    monkeypatch.setattr(model_pool, "enable_provider", lambda *a, **k: enabled.append((a, k)))

    async def _persist():
        persist_calls["n"] += 1

    # The new PUBLIC facade wrapper the route layer must call instead of the
    # private _persist_provider_state.
    monkeypatch.setattr(model_pool, "persist_provider_state", _persist)

    async with _client() as client:
        disable_resp = await client.post(
            "/admin/ai-provider-inventory/disable", json={"provider": "gemini"}
        )
        enable_resp = await client.post(
            "/admin/ai-provider-inventory/enable", json={"provider": "gemini"}
        )

    assert disable_resp.status_code == 200 and disable_resp.json()["disabled"] is True
    assert enable_resp.status_code == 200 and enable_resp.json()["enabled"] is True
    assert persist_calls["n"] == 2
    assert disabled and enabled


async def test_refresh_returns_202_and_status_route_reflects_completion(monkeypatch):
    _dev(monkeypatch)

    async def _fake_refresh():
        return {"status": "completed", "model_counts": {"gemini": 3}}

    monkeypatch.setattr(admin_routes, "_refresh_registry", _fake_refresh)

    async with _client() as client:
        resp = await client.post("/admin/ai-provider-inventory/refresh")
        assert resp.status_code == 202
        body = resp.json()
        assert body["status"] == "queued"
        task_id = body["task_id"]

        # Drive the fire-and-forget asyncio task to completion deterministically.
        task = admin_routes._TASK_OBJECTS.get(task_id)
        if task is not None:
            await task

        status_resp = await client.get(f"/admin/ai-provider-inventory/probe-all/{task_id}")

    assert status_resp.status_code == 200
    status_body = status_resp.json()
    assert status_body["task_id"] == task_id
    assert status_body["status"] == "completed"
    assert status_body["model_counts"] == {"gemini": 3}


async def test_task_status_dict_bounded_by_count_and_evicts_oldest(monkeypatch):
    """`_TASK_STATUS` must not grow unbounded: capped at the 50 most recent dispatches,
    evicting the oldest (by insertion order) first."""
    _dev(monkeypatch)
    monkeypatch.setattr(admin_routes, "_TASK_STATUS", {})
    monkeypatch.setattr(admin_routes, "_TASK_OBJECTS", {})

    async def _noop():
        return {}

    cap = 50
    task_ids = [
        admin_routes._spawn_task(_noop, on_success=lambda _result: {}) for _ in range(cap + 5)
    ]

    # No `await` has happened yet, so none of the fire-and-forget runners have
    # executed — this asserts the synchronous, deterministic state right after
    # dispatch.
    assert len(admin_routes._TASK_STATUS) <= cap
    for evicted_id in task_ids[:5]:
        assert evicted_id not in admin_routes._TASK_STATUS
    for retained_id in task_ids[-5:]:
        assert retained_id in admin_routes._TASK_STATUS

    # Drain the fire-and-forget runners so none are left pending at teardown.
    pending = list(admin_routes._TASK_OBJECTS.values())
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)


async def test_probe_all_status_unknown_task(monkeypatch):
    _dev(monkeypatch)
    async with _client() as client:
        resp = await client.get("/admin/ai-provider-inventory/probe-all/does-not-exist")
    assert resp.status_code == 200
    assert resp.json() == {"task_id": "does-not-exist", "status": "unknown", "results": []}


async def test_quarantine_post_and_delete(monkeypatch):
    _dev(monkeypatch)
    quarantine = AsyncMock()
    clear = AsyncMock(return_value=True)
    refresh = AsyncMock(return_value={})
    monkeypatch.setattr(model_registry, "quarantine_model", quarantine)
    monkeypatch.setattr(model_registry, "clear_quarantine", clear)
    monkeypatch.setattr(model_registry, "refresh_all", refresh)

    async with _client() as client:
        post = await client.post(
            "/admin/ai-provider-inventory/quarantine",
            json={"provider": "gemini", "model_id": "m1"},
        )
        delete = await client.request(
            "DELETE",
            "/admin/ai-provider-inventory/quarantine",
            json={"provider": "gemini", "model_id": "m1"},
        )

    assert post.status_code == 200 and post.json()["quarantined"] is True
    assert delete.status_code == 200
    assert delete.json()["cleared"] is True and delete.json()["refreshed"] is True
    quarantine.assert_awaited_once_with("gemini", "m1", reason="manual_off")
    clear.assert_awaited_once_with("gemini", "m1")
    refresh.assert_awaited_once()
