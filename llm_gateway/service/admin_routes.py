"""Service-side AI / provider-inventory admin routes.

Ported verbatim (response shapes included) from ``src.api.v1.admin_ai`` so the
app-side proxy (``GatewayAdminClient``) is byte-for-byte transparent to the admin
UI. Mounted under ``/admin`` in ``service.app`` behind the same
``require_gateway_token`` shared secret as the generate endpoints.

Two host-side concerns are handled locally rather than delegated to Celery, since
the standalone service has no broker:

* The long-running dispatches (``refresh`` / ``probe-all`` / ``certify``) run as
  fire-and-return-202 ``asyncio`` tasks. Their status lives in a PROCESS-LOCAL
  dict keyed by a per-dispatch uuid (``_TASK_STATUS``) — it mirrors the
  Celery-task-id UX without a shared result backend, so a status GET that lands
  on a different replica (or after a restart) returns ``{"status": "unknown"}``.
* ``refresh`` reuses the control plane's ported job body
  (``control_plane._refresh_registry``) instead of duplicating the
  ``refresh_all`` + ``set_dynamic_records`` logic.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from llm_gateway import _host
from llm_gateway._host import get_logger
from llm_gateway.control_plane import _refresh_registry
from llm_gateway.engine.model_pool_facade import AI_ALERT_REDIS_KEY, model_pool
from llm_gateway.engine.model_registry import model_registry
from llm_gateway.service import consumers
from llm_gateway.service.auth import require_gateway_token

logger = get_logger("llm_gateway.service.admin")

# Auth is enforced router-wide: every admin route requires the shared secret.
router = APIRouter(dependencies=[Depends(require_gateway_token)])


# ── Process-local async task registry (probe-all / certify / refresh) ─────────
# Scope: this replica's memory only. Keyed by a per-dispatch uuid to mirror the
# Celery-task-id UX; there is no shared result backend, so status is unknown on
# any other replica and after a restart.
_TASK_STATUS: dict[str, dict[str, Any]] = {}
_TASK_OBJECTS: dict[str, asyncio.Task[Any]] = {}

# The Celery original expired task status after 1h via a Redis TTL. This
# process-local dict has no external eviction, so every write bounds it by
# both age and count to avoid an unbounded memory leak on long-lived replicas.
_TASK_STATUS_MAX_ENTRIES = 50
_TASK_STATUS_MAX_AGE_SECONDS = 3600.0


def _record_task_status(task_id: str, payload: dict[str, Any]) -> None:
    """Insert/update a task's status, then cap `_TASK_STATUS` by age and count."""
    payload["created_at"] = _TASK_STATUS.get(task_id, {}).get("created_at", time.time())
    _TASK_STATUS[task_id] = payload
    cutoff = time.time() - _TASK_STATUS_MAX_AGE_SECONDS
    for stale_id in [tid for tid, p in _TASK_STATUS.items() if p.get("created_at", 0) < cutoff]:
        _TASK_STATUS.pop(stale_id, None)
    while len(_TASK_STATUS) > _TASK_STATUS_MAX_ENTRIES:
        _TASK_STATUS.pop(next(iter(_TASK_STATUS)))


def _spawn_task(
    coro_factory: Callable[[], Awaitable[Any]],
    *,
    on_success: Callable[[Any], dict[str, Any]],
) -> str:
    """Fire a background job, record its status under a fresh uuid, return the id."""
    task_id = uuid.uuid4().hex
    _record_task_status(task_id, {"task_id": task_id, "status": "queued", "results": []})

    async def _runner() -> None:
        _record_task_status(task_id, {"task_id": task_id, "status": "running", "results": []})
        try:
            result = await coro_factory()
            payload = dict(on_success(result))
            payload.setdefault("task_id", task_id)
            payload.setdefault("status", "completed")
            payload.setdefault("results", [])
        except Exception as exc:  # noqa: BLE001 - surfaced via the status dict
            logger.warning("admin_background_task_failed", task_id=task_id, error=str(exc))
            payload = {
                "task_id": task_id,
                "status": "failed",
                "results": [],
                "error": str(exc),
            }
        _record_task_status(task_id, payload)

    task = asyncio.create_task(_runner())
    _TASK_OBJECTS[task_id] = task
    task.add_done_callback(lambda completed: _TASK_OBJECTS.pop(task_id, None))
    return task_id


# ── Read routes ───────────────────────────────────────────────────────────────


@router.get("/ai-health")
async def get_ai_health() -> list[dict[str, Any]]:
    """Get the health status of all AI models in the pool."""
    return await model_pool.get_shared_health(_host.redis_client)


@router.get("/ai-runtime-metrics")
async def get_ai_runtime_metrics() -> dict[str, Any]:
    return await model_pool.get_runtime_metrics(_host.redis_client)


@router.get("/ai-provider-inventory")
async def get_ai_provider_inventory() -> dict[str, Any]:
    """Return admin-safe provider inventory and free-routing state."""
    return await model_pool.get_provider_inventory(_host.redis_client)


# ── Long-running dispatches (fire-and-return-202 asyncio tasks) ────────────────


@router.post("/ai-provider-inventory/refresh", status_code=202)
async def refresh_ai_provider_inventory() -> dict[str, Any]:
    """Start a provider registry refresh (refresh_all + set_dynamic_records)."""
    task_id = _spawn_task(
        _refresh_registry,
        on_success=lambda result: {
            "results": [],
            "model_counts": result.get("model_counts", {}),
        },
    )
    logger.info("ai_provider_inventory_refresh_started", task_id=task_id)
    return {"task_id": task_id, "status": "queued", "message": "Provider refresh queued"}


@router.post("/ai-provider-inventory/probe-all", status_code=202)
async def probe_all_ai_providers() -> dict[str, Any]:
    """Probe the top routable model for every configured provider."""
    task_id = _spawn_task(
        model_pool.probe_all_configured_providers,
        on_success=lambda results: {"results": results},
    )
    logger.info("ai_provider_probe_all_started", task_id=task_id)
    return {"task_id": task_id, "status": "queued", "message": "Provider probe queued"}


@router.get("/ai-provider-inventory/probe-all/{task_id}")
async def get_probe_all_ai_providers_status(task_id: str) -> dict[str, Any]:
    """Return provider probe-all progress/results for an async task.

    Reads the process-local status dict; an unknown id (other replica / restart)
    resolves to ``{"status": "unknown", "results": []}``.
    """
    payload = _TASK_STATUS.get(task_id)
    if payload is None:
        return {"task_id": task_id, "status": "unknown", "results": []}
    result = dict(payload)
    result.setdefault("task_id", task_id)
    result.setdefault("results", [])
    return result


@router.post("/ai-provider-inventory/certify", status_code=202)
async def certify_ai_provider_inventory(payload: dict[str, Any]) -> dict[str, Any]:
    """Start bounded or deep certification probes for free provider routes."""
    provider = (payload.get("provider") or "").strip() or None
    credential_id = (payload.get("credential_id") or "").strip() or None
    full = bool(payload.get("full") or False)
    raw_limit = payload.get("limit")
    try:
        limit = int(raw_limit) if raw_limit is not None else None
    except (TypeError, ValueError):
        limit = None
    certify_kwargs: dict[str, Any] = {"provider": provider, "full": full, "limit": limit}
    if credential_id:
        certify_kwargs["credential_id"] = credential_id
    task_id = _spawn_task(
        lambda: model_pool.certify_provider_models(**certify_kwargs),
        on_success=lambda result: {
            "results": result.get("results", []),
            "status": result.get("status", "completed"),
        },
    )
    logger.info(
        "ai_provider_certification_started",
        task_id=task_id,
        provider=provider,
        credential_id=credential_id,
        full=full,
        limit=limit,
    )
    response = {
        "task_id": task_id,
        "status": "queued",
        "provider": provider,
        "full": full,
        "message": "Provider certification queued",
    }
    if credential_id:
        response["credential_id"] = credential_id
    return response


# ── Routing / probe ────────────────────────────────────────────────────────────


@router.post("/ai-provider-inventory/routing-preview")
async def preview_ai_provider_routing(payload: dict[str, Any]) -> dict[str, Any]:
    """Preview top routing candidates without making a model call."""
    routing_profile = str(payload.get("routing_profile") or "admin_summary")
    required_capabilities = {
        str(capability) for capability in payload.get("required_capabilities") or [] if capability
    }
    preferred_capabilities = {
        str(capability) for capability in payload.get("preferred_capabilities") or [] if capability
    }
    try:
        limit = int(payload.get("limit") or 10)
    except (TypeError, ValueError):
        limit = 10
    return await model_pool.routing_preview(
        routing_profile=routing_profile,
        required_capabilities=required_capabilities or None,
        preferred_capabilities=preferred_capabilities or None,
        limit=limit,
    )


@router.post("/ai-provider-inventory/{provider}/probe")
async def probe_ai_provider(
    provider: str,
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Probe the top routable model for a provider."""
    cleaned = provider.strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail="provider is required")
    credential_id = ((payload or {}).get("credential_id") or "").strip() or None
    if credential_id:
        result = await model_pool.probe_provider(cleaned, credential_id=credential_id)
    else:
        result = await model_pool.probe_provider(cleaned)
    result.setdefault("provider", cleaned)
    if credential_id:
        result.setdefault("credential_id", credential_id)
    result.setdefault("message", f"Provider {cleaned} probed")
    logger.info(
        "ai_provider_probed",
        provider=cleaned,
        credential_id=credential_id,
        status=result.get("status"),
    )
    return result


# ── Manual state mutation (disable / enable / clear) ──────────────────────────


@router.post("/ai-provider-inventory/disable")
async def disable_ai_provider(payload: dict[str, str]) -> dict[str, Any]:
    """Manually disable a provider without exposing provider secrets."""
    provider = (payload.get("provider") or "").strip()
    credential_id = (payload.get("credential_id") or "").strip() or None
    reason = (payload.get("reason") or "manual_off").strip()
    if not provider:
        raise HTTPException(status_code=400, detail="provider is required")
    if credential_id:
        model_pool.disable_provider(provider, reason, credential_id=credential_id)
    else:
        model_pool.disable_provider(provider, reason)
    await model_pool.persist_provider_state()
    logger.info(
        "ai_provider_disabled",
        provider=provider,
        credential_id=credential_id,
        reason=reason,
    )
    target = f"Provider {provider} credential {credential_id}" if credential_id else f"Provider {provider}"
    response = {
        "provider": provider,
        "disabled": True,
        "before": "enabled",
        "after": "manually_disabled",
        "message": f"{target} disabled",
    }
    if credential_id:
        response["credential_id"] = credential_id
    return response


@router.post("/ai-provider-inventory/enable")
async def enable_ai_provider(payload: dict[str, str]) -> dict[str, Any]:
    """Re-enable a manually disabled provider."""
    provider = (payload.get("provider") or "").strip()
    credential_id = (payload.get("credential_id") or "").strip() or None
    if not provider:
        raise HTTPException(status_code=400, detail="provider is required")
    if credential_id:
        model_pool.enable_provider(provider, credential_id=credential_id)
    else:
        model_pool.enable_provider(provider)
    await model_pool.persist_provider_state()
    logger.info("ai_provider_enabled", provider=provider, credential_id=credential_id)
    target = f"Provider {provider} credential {credential_id}" if credential_id else f"Provider {provider}"
    response = {
        "provider": provider,
        "enabled": True,
        "before": "manually_disabled",
        "after": "unknown_until_probe",
        "message": f"{target} enabled; health is unknown until the next probe",
    }
    if credential_id:
        response["credential_id"] = credential_id
    return response


@router.post("/ai-provider-inventory/circuit-breaker/clear")
async def clear_ai_provider_circuit_breaker(payload: dict[str, str]) -> dict[str, Any]:
    """Clear provider/model cooldown state."""
    provider = (payload.get("provider") or "").strip()
    credential_id = (payload.get("credential_id") or "").strip() or None
    model_id = (payload.get("model_id") or "").strip() or None
    if not provider:
        raise HTTPException(status_code=400, detail="provider is required")
    if credential_id:
        cleared = model_pool.clear_circuit_breaker(
            provider=provider,
            model_id=model_id,
            credential_id=credential_id,
        )
    else:
        cleared = model_pool.clear_circuit_breaker(provider=provider, model_id=model_id)
    await model_pool.persist_provider_state()
    logger.info(
        "ai_provider_circuit_breaker_cleared",
        provider=provider,
        credential_id=credential_id,
        model_id=model_id,
        cleared=cleared,
    )
    response = {
        "provider": provider,
        "model_id": model_id,
        "cleared": cleared,
        "after": "unknown_until_probe" if cleared else "unchanged",
        "message": "Circuit breaker cleared" if cleared else "No circuit breaker state found",
    }
    if credential_id:
        response["credential_id"] = credential_id
    return response


@router.post("/ai-provider-inventory/capability-mismatch/clear")
async def clear_ai_provider_capability_mismatch(payload: dict[str, str]) -> dict[str, Any]:
    """Clear a learned provider/model capability mismatch."""
    provider = (payload.get("provider") or "").strip()
    credential_id = (payload.get("credential_id") or "").strip() or None
    model_id = (payload.get("model_id") or "").strip() or None
    capability = (payload.get("capability") or "").strip() or None
    if not provider:
        raise HTTPException(status_code=400, detail="provider is required")
    if credential_id:
        cleared = await model_pool.clear_capability_mismatch(
            provider,
            model_id,
            capability,
            credential_id=credential_id,
        )
    else:
        cleared = await model_pool.clear_capability_mismatch(provider, model_id, capability)
    response = {
        "provider": provider,
        "model_id": model_id,
        "capability": capability,
        "cleared": cleared,
    }
    if credential_id:
        response["credential_id"] = credential_id
    return response


# ── Quarantine ─────────────────────────────────────────────────────────────────


@router.post("/ai-provider-inventory/quarantine")
async def quarantine_ai_provider_model(payload: dict[str, str]) -> dict[str, Any]:
    """Quarantine a provider model without exposing provider secrets."""
    provider = (payload.get("provider") or "").strip()
    model_id = (payload.get("model_id") or "").strip()
    reason = (payload.get("reason") or "manual_off").strip()
    if not provider or not model_id:
        raise HTTPException(status_code=400, detail="provider and model_id are required")
    await model_registry.quarantine_model(provider, model_id, reason=reason)
    logger.info("ai_provider_model_quarantined", provider=provider, model_id=model_id, reason=reason)
    return {
        "provider": provider,
        "model_id": model_id,
        "quarantined": True,
        "message": f"Model {model_id} quarantined",
    }


@router.delete("/ai-provider-inventory/quarantine")
async def clear_ai_provider_model_quarantine(payload: dict[str, str]) -> dict[str, Any]:
    """Clear a manual or automatic model quarantine."""
    provider = (payload.get("provider") or "").strip()
    model_id = (payload.get("model_id") or "").strip()
    if not provider or not model_id:
        raise HTTPException(status_code=400, detail="provider and model_id are required")
    cleared = await model_registry.clear_quarantine(provider, model_id)
    refreshed = False
    if cleared:
        await model_registry.refresh_all()
        refreshed = True
    return {
        "provider": provider,
        "model_id": model_id,
        "cleared": cleared,
        "refreshed": refreshed,
        "message": "Model recovered" if cleared else "Model was not quarantined",
    }


@router.post("/ai-provider-inventory/quarantine/clear")
async def clear_ai_provider_model_quarantine_post(payload: dict[str, str]) -> dict[str, Any]:
    """Clear a manual or automatic model quarantine via POST for browser clients."""
    return await clear_ai_provider_model_quarantine(payload)


# ── Alerts ─────────────────────────────────────────────────────────────────────


@router.get("/ai-alerts")
async def get_ai_alerts() -> dict[str, Any]:
    """Return active AI failure alerts for the admin dashboard."""
    alerts = await model_pool.get_ai_alerts(_host.redis_client)
    unacknowledged = [a for a in alerts if not a.get("acknowledged")]
    return {
        "alerts": alerts,
        "total": len(alerts),
        "unacknowledged": len(unacknowledged),
    }


async def _acknowledge_ai_alert_by_id(alert_id: str) -> dict[str, Any]:
    redis = _host.redis_client
    durable_acknowledged = await _host.acknowledge_ai_alert(alert_id)
    try:
        raw_alerts = await redis.lrange(AI_ALERT_REDIS_KEY, 0, 49)
        updated_alerts = []
        found = False
        for raw in raw_alerts or []:
            try:
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8")
                alert = json.loads(raw)
                if isinstance(alert, dict) and alert.get("id") == alert_id:
                    alert["acknowledged"] = True
                    found = True
                updated_alerts.append(json.dumps(alert))
            except (TypeError, ValueError, json.JSONDecodeError):
                updated_alerts.append(raw if isinstance(raw, str) else raw.decode("utf-8"))

        if found and updated_alerts:
            pipeline = redis.pipeline(transaction=False)
            pipeline.delete(AI_ALERT_REDIS_KEY)
            for alert_json in updated_alerts:
                pipeline.rpush(AI_ALERT_REDIS_KEY, alert_json)
            pipeline.expire(AI_ALERT_REDIS_KEY, 24 * 60 * 60)
            await pipeline.execute()

        return {"acknowledged": found or durable_acknowledged, "alert_id": alert_id}
    except Exception as exc:
        if durable_acknowledged:
            return {"acknowledged": True, "alert_id": alert_id}
        return {"acknowledged": False, "alert_id": alert_id, "error": str(exc)}


@router.post("/ai-alerts/acknowledge")
async def acknowledge_ai_alert(payload: dict[str, Any]) -> dict[str, Any]:
    """Mark an AI alert as acknowledged."""
    alert_id = (payload.get("alert_id") or "").strip()
    if not alert_id:
        raise HTTPException(status_code=400, detail="alert_id is required")
    return await _acknowledge_ai_alert_by_id(alert_id)


@router.post("/ai-alerts/{alert_id:path}/acknowledge")
async def acknowledge_ai_alert_legacy(alert_id: str) -> dict[str, Any]:
    """Mark an AI alert as acknowledged using the legacy path-based route."""
    return await _acknowledge_ai_alert_by_id(alert_id)


# ── Consumer registry (P2.1) ────────────────────────────────────────────────────


def _coerce_positive_int(value: Any) -> int:
    """Parse an operator-supplied rpm/rpd limit as a positive int, else 400."""
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail="limits must be integers") from None
    if parsed <= 0:
        raise HTTPException(status_code=400, detail="limits must be positive")
    return parsed


@router.post("/consumers", status_code=201)
async def create_consumer(payload: dict[str, Any]) -> dict[str, Any]:
    """Create a consumer. The plaintext key is returned exactly ONCE."""
    name = (payload.get("name") or "").strip()
    if not name:
        raise HTTPException(status_code=400, detail="name is required")
    rpm_limit = (
        _coerce_positive_int(payload["rpm_limit"])
        if payload.get("rpm_limit") is not None
        else consumers.DEFAULT_RPM_LIMIT
    )
    rpd_limit = (
        _coerce_positive_int(payload["rpd_limit"])
        if payload.get("rpd_limit") is not None
        else consumers.DEFAULT_RPD_LIMIT
    )
    try:
        view, key = await consumers.create_consumer(name, rpm_limit=rpm_limit, rpd_limit=rpd_limit)
    except consumers.ConsumerNameConflict:
        raise HTTPException(status_code=409, detail="consumer name already exists") from None
    logger.info("llm_gateway_consumer_created", consumer_id=view["id"], name=name)
    return {"id": view["id"], "name": view["name"], "key": key}


@router.get("/consumers")
async def list_consumers() -> dict[str, Any]:
    """List consumers (admin-safe view; never returns key hashes)."""
    return {"consumers": await consumers.list_consumers()}


@router.patch("/consumers/{consumer_id}")
async def patch_consumer(consumer_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Enable/disable a consumer or change its rpm/rpd limits."""
    enabled = payload.get("enabled")
    if enabled is not None and not isinstance(enabled, bool):
        raise HTTPException(status_code=400, detail="enabled must be a boolean")
    rpm_limit = (
        _coerce_positive_int(payload["rpm_limit"]) if payload.get("rpm_limit") is not None else None
    )
    rpd_limit = (
        _coerce_positive_int(payload["rpd_limit"]) if payload.get("rpd_limit") is not None else None
    )
    view = await consumers.update_consumer(
        consumer_id, enabled=enabled, rpm_limit=rpm_limit, rpd_limit=rpd_limit
    )
    if view is None:
        raise HTTPException(status_code=404, detail="consumer not found")
    logger.info("llm_gateway_consumer_updated", consumer_id=consumer_id)
    return view
