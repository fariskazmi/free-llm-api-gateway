"""Readiness state for AI provider inventory bootstrap."""

from __future__ import annotations

import time
from typing import Any

from llm_gateway._host import get_runtime_state, set_runtime_state

AI_PROVIDER_INVENTORY_BOOTSTRAP_STATUS_KEY = (
    "ai:provider_inventory_bootstrap_status:v1"
)
AI_PROVIDER_INVENTORY_BOOTSTRAP_STATUS_TTL_SECONDS = 6 * 60 * 60

AI_PROVIDER_INVENTORY_WARMING_MESSAGE = "AI provider inventory is warming."

_READINESS_MESSAGES = {
    "disabled": "AI model registry is disabled.",
    "unconfigured": "No configured AI providers are available.",
    "warming": AI_PROVIDER_INVENTORY_WARMING_MESSAGE,
    "ready": "AI provider inventory is ready.",
    "empty": "AI provider inventory is empty.",
    "error": "AI provider inventory bootstrap failed.",
}
_VALID_READINESS_STATES = set(_READINESS_MESSAGES)


def _message_for_state(state: str) -> str:
    return _READINESS_MESSAGES.get(state, "AI provider inventory readiness is unknown.")


async def get_ai_inventory_bootstrap_status() -> dict[str, Any] | None:
    """Return the last persisted provider-inventory bootstrap status."""
    payload = await get_runtime_state(AI_PROVIDER_INVENTORY_BOOTSTRAP_STATUS_KEY)
    return payload if isinstance(payload, dict) else None


async def set_ai_inventory_bootstrap_status(
    *,
    state: str,
    phase: str | None = None,
    task_id: str | None = None,
    message: str | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    """Persist the provider-inventory bootstrap status in durable runtime state."""
    normalized_state = state if state in _VALID_READINESS_STATES else "error"
    existing = await get_ai_inventory_bootstrap_status()
    now = time.time()
    bootstrap_started_at = (
        existing.get("bootstrap_started_at") if isinstance(existing, dict) else None
    )
    if normalized_state == "warming":
        bootstrap_started_at = bootstrap_started_at or now
        bootstrap_completed_at = None
    else:
        bootstrap_completed_at = now

    payload: dict[str, Any] = {
        "state": normalized_state,
        "message": message or _message_for_state(normalized_state),
        "bootstrap_task_id": task_id
        if task_id is not None
        else (existing or {}).get("bootstrap_task_id"),
        "bootstrap_started_at": bootstrap_started_at,
        "bootstrap_completed_at": bootstrap_completed_at,
        "bootstrap_error": error if normalized_state == "error" else None,
        "phase": phase,
        "updated_at": now,
    }
    await set_runtime_state(
        AI_PROVIDER_INVENTORY_BOOTSTRAP_STATUS_KEY,
        payload,
        ttl_seconds=AI_PROVIDER_INVENTORY_BOOTSTRAP_STATUS_TTL_SECONDS
        if normalized_state == "warming"
        else None,
    )
    return payload


def is_ai_inventory_warming(status: dict[str, Any] | None) -> bool:
    """Return whether the persisted bootstrap status represents active warming."""
    return bool(isinstance(status, dict) and status.get("state") == "warming")


def build_ai_provider_inventory_readiness(
    *,
    registry_enabled: bool,
    configured_provider_count: int,
    registry_records: int,
    routable_candidates: int,
    bootstrap_status: dict[str, Any] | None,
) -> dict[str, Any]:
    """Build an admin-safe readiness payload for provider inventory."""
    bootstrap_state = (
        str(bootstrap_status.get("state"))
        if isinstance(bootstrap_status, dict) and bootstrap_status.get("state")
        else None
    )
    if not registry_enabled:
        state = "disabled"
    elif configured_provider_count <= 0:
        state = "unconfigured"
    elif bootstrap_state == "warming":
        state = "warming"
    elif bootstrap_state == "error":
        state = "error"
    elif routable_candidates > 0:
        state = "ready"
    elif registry_records > 0:
        state = "empty"
    else:
        state = "empty"

    return {
        "state": state,
        "message": (
            str(bootstrap_status.get("message"))
            if isinstance(bootstrap_status, dict)
            and bootstrap_status.get("state") == state
            and bootstrap_status.get("message")
            else _message_for_state(state)
        ),
        "registry_records": registry_records,
        "routable_candidates": routable_candidates,
        "bootstrap_task_id": (
            bootstrap_status.get("bootstrap_task_id")
            if isinstance(bootstrap_status, dict)
            else None
        ),
        "bootstrap_started_at": (
            bootstrap_status.get("bootstrap_started_at")
            if isinstance(bootstrap_status, dict)
            else None
        ),
        "bootstrap_completed_at": (
            bootstrap_status.get("bootstrap_completed_at")
            if isinstance(bootstrap_status, dict)
            else None
        ),
        "bootstrap_error": (
            bootstrap_status.get("bootstrap_error")
            if isinstance(bootstrap_status, dict)
            else None
        ),
    }
