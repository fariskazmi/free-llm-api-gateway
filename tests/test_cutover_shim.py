"""P1.11 cutover: SDK-backed shim, beat handoff, and readiness delegation.

These tests exercise the three seams that flip when ``LLM_GATEWAY_URL`` is set:

1. ``llm_gateway.engine.model_pool_facade`` rebinds ``model_pool`` to an ``LLMGatewayClient``
   (HTTP transport) while keeping every engine symbol importable.
2. ``build_beat_schedule()`` drops the two gateway-owned AI beat entries.
3. ``bootstrap_ai_provider_inventory()`` delegates readiness to the gateway's
   ``/readyz`` instead of running the local inventory-check/send_task path.

Reload hygiene (IMPORTANT): the shim is a *proxied* module — ``install_proxy``
sets ``model_pool.__class__`` to a ``_ProxyModule`` whose ``__setattr__``
FORWARDS writes to the engine facade. A naive ``importlib.reload`` re-executes
``shim.__class__ = _ProxyModule`` while the class is already ``_ProxyModule``,
which forwards the ``__class__`` write and corrupts the SHARED engine facade
(RecursionError on any later missing-attr lookup). ``_reload_clean`` resets the
class to a plain ``ModuleType`` via ``object.__setattr__`` (bypassing the
forwarding ``__setattr__``) before reloading, and the ``shim_module`` fixture
always restores local mode afterwards so a reload cannot poison other tests.
"""

from __future__ import annotations

import importlib
import types

import httpx
import pytest


def _reload_clean(module) -> None:
    """Reload a proxied shim module without corrupting the engine facade.

    See the module docstring: resetting ``__class__`` through the normal
    attribute protocol would hit ``_ProxyModule.__setattr__`` and forward the
    write to the shared engine module. ``object.__setattr__`` bypasses that.
    """
    object.__setattr__(module, "__class__", types.ModuleType)
    importlib.reload(module)


@pytest.fixture
def shim_module():
    """Yield the ``model_pool`` shim and guarantee local mode is restored.

    Any test that flips ``LLM_GATEWAY_URL`` + reloads the shim is torn down back
    to the in-process engine singleton so subsequent test files see the
    pre-cutover state.
    """
    import llm_gateway.engine.model_pool_facade as shim
    from llm_gateway.settings import gateway_settings

    original_url = gateway_settings.LLM_GATEWAY_URL
    try:
        yield shim
    finally:
        gateway_settings.LLM_GATEWAY_URL = original_url
        _reload_clean(shim)


# ── Shim ──────────────────────────────────────────────────────────────────


def test_shim_is_engine_singleton_in_local_mode(shim_module):
    """Without the env, ``model_pool`` is the in-process engine singleton."""
    import llm_gateway.engine.model_pool_facade as facade
    from llm_gateway.settings import gateway_settings

    gateway_settings.LLM_GATEWAY_URL = ""
    _reload_clean(shim_module)

    assert shim_module.model_pool is facade.model_pool


def test_shim_rebinds_to_llm_gateway_client_when_url_set(shim_module):
    """With the env set, ``model_pool`` becomes an HTTP-backed SDK client while
    engine exceptions and private parsing helpers stay importable."""
    from llm_gateway import contract
    from llm_gateway.client import LLMGatewayClient
    from llm_gateway.settings import gateway_settings

    gateway_settings.LLM_GATEWAY_URL = "http://llm-gateway.test:8100"
    _reload_clean(shim_module)

    from llm_gateway.engine.model_pool_facade import AllModelsExhaustedError, model_pool

    assert isinstance(model_pool, LLMGatewayClient)
    # The contract exception the ~28 consumers catch must resolve to the SAME
    # class either way.
    assert AllModelsExhaustedError is contract.AllModelsExhaustedError
    # Private parsing helpers stay reachable (the debug-script contract).
    from llm_gateway.engine.model_pool_facade import (  # noqa: F401
        _clean_malformed_json,
        _extract_json_payload,
        _is_schema_fragment,
    )


def test_shim_reload_does_not_corrupt_engine_facade(shim_module):
    """The reload must not turn the shared engine facade into a proxy of itself
    (the ``_ProxyModule.__setattr__`` ``__class__``-forwarding trap)."""
    import llm_gateway.engine.model_pool_facade as facade
    from llm_gateway.settings import gateway_settings

    gateway_settings.LLM_GATEWAY_URL = "http://llm-gateway.test:8100"
    _reload_clean(shim_module)

    assert type(facade) is types.ModuleType
    # A missing attribute must raise AttributeError, not recurse.
    with pytest.raises(AttributeError):
        facade.definitely_missing_attribute_xyz  # noqa: B018


def test_shim_local_mode_setattr_still_forwards_after_reload_cycle(shim_module):
    """After a gateway reload + local restore, ``monkeypatch.setattr`` on the
    shim must still forward to the engine (the ``test_legacy_setattr_forwards_
    to_engine`` contract)."""
    import llm_gateway.engine.model_pool_facade as facade
    from llm_gateway.settings import gateway_settings

    gateway_settings.LLM_GATEWAY_URL = "http://llm-gateway.test:8100"
    _reload_clean(shim_module)
    gateway_settings.LLM_GATEWAY_URL = ""
    _reload_clean(shim_module)

    original = facade.model_pool
    sentinel = object()
    try:
        shim_module.model_pool = sentinel
        assert facade.model_pool is sentinel
    finally:
        shim_module.model_pool = original


# ── Beat handoff ──────────────────────────────────────────────────────────

# The two AI beat entries the gateway control plane owns once external.
_GATEWAY_OWNED_BEAT_ENTRIES = {
    "model-registry-refresh",
    "model-certification-periodic",
}


def test_beat_schedule_drops_only_gateway_owned_entries_when_url_set(monkeypatch):
    from llm_gateway.settings import gateway_settings
    from src.workers import celery_app

    monkeypatch.setattr(gateway_settings, "LLM_GATEWAY_URL", "")
    base_keys = set(celery_app.build_beat_schedule())

    monkeypatch.setattr(gateway_settings, "LLM_GATEWAY_URL", "http://llm-gateway:8100")
    gateway_keys = set(celery_app.build_beat_schedule())

    assert base_keys - gateway_keys == _GATEWAY_OWNED_BEAT_ENTRIES
    # circuit-breaker-check is the RETAILER circuit breaker (app domain), NOT the
    # AI provider one — it must STAY on the app-side beat unconditionally.
    assert "circuit-breaker-check" in gateway_keys


def test_beat_schedule_unchanged_without_url(monkeypatch):
    from llm_gateway.settings import gateway_settings
    from src.workers import celery_app

    monkeypatch.setattr(gateway_settings, "LLM_GATEWAY_URL", "")
    keys = set(celery_app.build_beat_schedule())

    # All gateway-adjacent entries (incl. circuit-breaker-check) present locally.
    assert _GATEWAY_OWNED_BEAT_ENTRIES <= keys
    assert "circuit-breaker-check" in keys


# ── Readiness delegation ──────────────────────────────────────────────────


class _FakeResponse:
    def __init__(self, status_code: int) -> None:
        self.status_code = status_code


def _patch_readiness(monkeypatch) -> list[dict]:
    """Capture ``set_ai_inventory_bootstrap_status`` calls; return the buffer."""
    updates: list[dict] = []

    async def _set_status(**kwargs):
        updates.append(kwargs)
        return kwargs

    monkeypatch.setattr(
        "src.workers.ai.inventory_readiness.set_ai_inventory_bootstrap_status",
        _set_status,
    )
    return updates


def _guard_local_path(monkeypatch) -> None:
    """Fail loudly if the local send_task path runs in gateway mode."""

    def _boom(*_args, **_kwargs):
        raise AssertionError("local send_task must not run in gateway mode")

    monkeypatch.setattr("src.workers.celery_app.celery_app.send_task", _boom)


async def test_bootstrap_delegates_ready_when_gateway_returns_200(monkeypatch):
    from src.core import ai_inventory_bootstrap as module
    from llm_gateway.settings import gateway_settings

    monkeypatch.setattr(gateway_settings, "LLM_GATEWAY_URL", "http://llm-gateway:8100")
    updates = _patch_readiness(monkeypatch)
    _guard_local_path(monkeypatch)

    async def _get(self, url, *args, **kwargs):
        assert url == "http://llm-gateway:8100/readyz"
        return _FakeResponse(200)

    monkeypatch.setattr(httpx.AsyncClient, "get", _get)

    result = await module.bootstrap_ai_provider_inventory()

    assert result == "gateway_ready"
    assert updates == [
        {
            "state": "ready",
            "phase": "gateway",
            "message": "AI provider inventory is ready (llm-gateway).",
        }
    ]


async def test_bootstrap_delegates_warming_when_gateway_returns_503(monkeypatch):
    from src.core import ai_inventory_bootstrap as module
    from llm_gateway.settings import gateway_settings

    monkeypatch.setattr(gateway_settings, "LLM_GATEWAY_URL", "http://llm-gateway:8100")
    updates = _patch_readiness(monkeypatch)
    _guard_local_path(monkeypatch)

    async def _get(self, url, *args, **kwargs):
        return _FakeResponse(503)

    monkeypatch.setattr(httpx.AsyncClient, "get", _get)

    result = await module.bootstrap_ai_provider_inventory()

    assert result == "gateway_warming"
    assert updates == [
        {
            "state": "warming",
            "phase": "gateway",
            "message": "AI provider inventory is warming (llm-gateway).",
        }
    ]


async def test_bootstrap_warming_when_gateway_unreachable(monkeypatch):
    # Fail-safe: an unreachable gateway is treated as warming (features stay
    # gated), never promoted to ready.
    from src.core import ai_inventory_bootstrap as module
    from llm_gateway.settings import gateway_settings

    monkeypatch.setattr(gateway_settings, "LLM_GATEWAY_URL", "http://llm-gateway:8100")
    updates = _patch_readiness(monkeypatch)
    _guard_local_path(monkeypatch)

    async def _get(self, url, *args, **kwargs):
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(httpx.AsyncClient, "get", _get)

    result = await module.bootstrap_ai_provider_inventory()

    assert result == "gateway_unreachable"
    assert updates == [
        {
            "state": "warming",
            "phase": "gateway_unreachable",
            "message": "AI provider inventory is warming (llm-gateway unreachable).",
        }
    ]


async def test_bootstrap_local_path_untouched_without_url(monkeypatch):
    # With no URL the gateway branch is skipped and the local path runs exactly
    # as before (here: disabled registry short-circuit, no HTTP call).
    from types import SimpleNamespace

    from src.core import ai_inventory_bootstrap as module
    from llm_gateway.settings import gateway_settings

    monkeypatch.setattr(gateway_settings, "LLM_GATEWAY_URL", "")
    monkeypatch.setattr(module, "settings", SimpleNamespace(AI_MODEL_REGISTRY_ENABLED=False))
    updates = _patch_readiness(monkeypatch)

    async def _get(self, url, *args, **kwargs):
        raise AssertionError("gateway /readyz must not be polled in local mode")

    monkeypatch.setattr(httpx.AsyncClient, "get", _get)

    result = await module.bootstrap_ai_provider_inventory()

    assert result == "skipped_disabled"
    assert updates == [
        {
            "state": "disabled",
            "phase": "skipped",
            "message": "AI model registry is disabled.",
        }
    ]


# ── Consumer-surface: client-safe capability checks (P1.11) ────────────────


async def test_kit_narrative_providers_configured_client_safe_in_gateway_mode(
    monkeypatch, shim_module
):
    """P1.11 Finding 1: in gateway mode ``model_pool`` is the SDK client, which
    exposes NO ``get_health()`` (the RED: ``_providers_configured`` used to call
    it and AttributeError). The fix routes the check through the client-safe
    ``can_generate``, mirroring the module's ``narrative_quality`` generate call,
    and returns a bool without raising."""
    from unittest.mock import AsyncMock

    from llm_gateway.client import LLMGatewayClient
    from llm_gateway.settings import gateway_settings

    gateway_settings.LLM_GATEWAY_URL = "http://llm-gateway.test:8100"
    _reload_clean(shim_module)

    from src.workers.ai import kit_narrative

    client = shim_module.model_pool
    assert isinstance(client, LLMGatewayClient)
    # The exact surface the pre-fix code AttributeError'd on is absent here.
    assert not hasattr(client, "get_health")

    # Point the consumer at the reloaded SDK client and stub its capability probe.
    monkeypatch.setattr(kit_narrative, "model_pool", client)
    monkeypatch.setattr(client, "can_generate", AsyncMock(return_value=True))

    assert await kit_narrative._providers_configured() is True
    client.can_generate.assert_awaited_once_with(routing_profile="narrative_quality")

    monkeypatch.setattr(client, "can_generate", AsyncMock(return_value=False))
    assert await kit_narrative._providers_configured() is False


async def test_risk_simulator_providers_configured_client_safe_in_gateway_mode(
    monkeypatch, shim_module
):
    """P1.11 Finding 1 (risk simulator half): same client-safe ``can_generate``
    gate — no ``get_health()`` AttributeError in gateway mode."""
    from unittest.mock import AsyncMock

    from llm_gateway.client import LLMGatewayClient
    from llm_gateway.settings import gateway_settings

    gateway_settings.LLM_GATEWAY_URL = "http://llm-gateway.test:8100"
    _reload_clean(shim_module)

    from src.workers.ai import risk_simulator_actions

    client = shim_module.model_pool
    assert isinstance(client, LLMGatewayClient)
    monkeypatch.setattr(risk_simulator_actions, "model_pool", client)
    monkeypatch.setattr(client, "can_generate", AsyncMock(return_value=True))

    assert await risk_simulator_actions._providers_configured() is True
    client.can_generate.assert_awaited_once_with(routing_profile="narrative_quality")


# ── Registry Celery tasks defused in gateway mode (P1.11 Finding 3) ────────

_REGISTRY_SKIP_RESULT = {"status": "skipped", "reason": "gateway_mode"}


def test_registry_tasks_skip_in_gateway_mode(monkeypatch):
    """P1.11 Finding 3: the registry tasks drive engine-only pool methods
    (set_dynamic_records / certify_provider_models / probe_all_configured_providers)
    that the SDK client does not expose. A stale broker message or manual
    send_task in gateway mode must skip (log + return a ``skipped`` result), never
    reach the async engine runner."""
    from llm_gateway.settings import gateway_settings
    from src.workers.tasks import model_registry_refresh as tasks

    def _boom(*_args, **_kwargs):
        raise AssertionError("engine path must not run in gateway mode")

    monkeypatch.setattr(gateway_settings, "LLM_GATEWAY_URL", "http://llm-gateway:8100")
    monkeypatch.setattr(tasks, "run_async_task", _boom)

    assert tasks.refresh_model_registry() == _REGISTRY_SKIP_RESULT
    assert tasks.certify_configured_provider_models() == _REGISTRY_SKIP_RESULT
    assert tasks.bootstrap_provider_inventory_audit() == _REGISTRY_SKIP_RESULT


def test_registry_tasks_run_locally_without_url(monkeypatch):
    """Rollback path: with no URL the guard is transparent and the task proceeds
    to the (here-stubbed) async engine runner exactly as before."""
    from llm_gateway.settings import gateway_settings
    from src.workers.tasks import model_registry_refresh as tasks

    def _fake_run(coro):
        coro.close()  # never awaited in this stub; close to silence the warning
        return {"status": "ran_local"}

    monkeypatch.setattr(gateway_settings, "LLM_GATEWAY_URL", "")
    monkeypatch.setattr(tasks, "run_async_task", _fake_run)

    assert tasks.refresh_model_registry() == {"status": "ran_local"}
