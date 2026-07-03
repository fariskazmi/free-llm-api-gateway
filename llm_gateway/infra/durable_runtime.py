"""Database-backed runtime state helpers.

These helpers keep Redis-backed dashboards and routing controls recoverable after
Redis is flushed or restarted. Callers should treat Redis as a best-effort cache
and use these helpers for durable state.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from datetime import datetime, timedelta, timezone
import time
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from llm_gateway.settings import gateway_settings as settings
from llm_gateway.infra.db import get_worker_session_factory
from llm_gateway.infra.logging import get_logger
from llm_gateway.infra.models import (
    AiAdminAlert,
    AiGenerationMetricAggregate,
    AiGenerationMetricEvent,
    RuntimeCounter,
    RuntimeState,
)

logger = get_logger(__name__)


def _enabled(session_factory: async_sessionmaker[AsyncSession] | None = None) -> bool:
    return bool(session_factory is not None or settings.DURABLE_STATE_ENABLED)


def _factory(
    session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> async_sessionmaker[AsyncSession]:
    return session_factory or get_worker_session_factory()


async def _rollback_quietly(session: AsyncSession) -> None:
    try:
        await session.rollback()
    except Exception:
        logger.debug("durable_state_rollback_failed")


async def set_runtime_state(
    state_key: str,
    payload: dict[str, Any],
    *,
    ttl_seconds: int | None = None,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> bool:
    if not _enabled(session_factory):
        return False
    expires_at = (
        datetime.now(timezone.utc) + timedelta(seconds=ttl_seconds)
        if ttl_seconds is not None
        else None
    )
    try:
        async with _factory(session_factory)() as session:
            row = await session.get(RuntimeState, state_key)
            if row is None:
                row = RuntimeState(state_key=state_key)
                session.add(row)
            row.payload = dict(payload)
            row.expires_at = expires_at
            await session.commit()
        return True
    except Exception as exc:
        logger.debug("durable_runtime_state_set_failed", state_key=state_key, error=str(exc))
        return False


async def get_runtime_state(
    state_key: str,
    *,
    allow_expired: bool = False,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> dict[str, Any] | None:
    if not _enabled(session_factory):
        return None
    try:
        async with _factory(session_factory)() as session:
            row = await session.get(RuntimeState, state_key)
            if row is None:
                return None
            if row.is_expired and not allow_expired:
                await session.delete(row)
                await session.commit()
                return None
            return dict(row.payload or {})
    except Exception as exc:
        logger.debug("durable_runtime_state_get_failed", state_key=state_key, error=str(exc))
        return None


async def delete_runtime_state(
    state_key: str,
    *,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> bool:
    if not _enabled(session_factory):
        return False
    try:
        async with _factory(session_factory)() as session:
            row = await session.get(RuntimeState, state_key)
            if row is None:
                return False
            await session.delete(row)
            await session.commit()
            return True
    except Exception as exc:
        logger.debug("durable_runtime_state_delete_failed", state_key=state_key, error=str(exc))
        return False


async def get_runtime_counter(
    counter_key: str,
    *,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> int | None:
    if not _enabled(session_factory):
        return None
    try:
        async with _factory(session_factory)() as session:
            row = await session.get(RuntimeCounter, counter_key)
            return int(row.value) if row is not None else 0
    except Exception as exc:
        logger.debug("durable_runtime_counter_get_failed", counter_key=counter_key, error=str(exc))
        return None


async def increment_runtime_counter(
    counter_key: str,
    *,
    amount: int = 1,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> int | None:
    if not _enabled(session_factory):
        return None
    try:
        async with _factory(session_factory)() as session:
            row = await session.get(RuntimeCounter, counter_key)
            if row is None:
                row = RuntimeCounter(counter_key=counter_key, value=0)
                session.add(row)
            row.value = int(row.value or 0) + amount
            await session.commit()
            return int(row.value)
    except Exception as exc:
        logger.debug(
            "durable_runtime_counter_increment_failed",
            counter_key=counter_key,
            error=str(exc),
        )
        return None


def _metric_key(scope: str, provider: str | None = None, model: str | None = None) -> str:
    if scope == "total":
        return "total"
    if scope == "provider":
        return f"provider:{provider}"
    return f"model:{provider}:{model}"


def _event_to_payload(event: AiGenerationMetricEvent) -> dict[str, Any]:
    return {
        "at": event.event_at,
        "provider": event.provider,
        "credential_id": event.credential_id,
        "model": event.model,
        "feature_name": event.feature_name,
        "routing_profile": event.routing_profile,
        "requested_capabilities": list(event.requested_capabilities or []),
        "structured_output_mode": event.structured_output_mode,
        "fallback_rank": event.fallback_rank,
        "failure_kind": event.failure_kind,
        "cooldown_until": event.cooldown_until,
        "quota_headers": dict(event.quota_headers or {}),
        "schema_name": event.schema_name,
        "success": event.success,
        "duration_ms": event.duration_ms,
        "error": event.error,
        "usage": event.usage_payload or {},
    }


def _aggregate_payload(
    aggregate: AiGenerationMetricAggregate | None,
    *,
    provider: str,
    configured: bool,
) -> dict[str, Any]:
    requests = int(aggregate.total_requests if aggregate else 0)
    successes = int(aggregate.total_successes if aggregate else 0)
    failures = int(aggregate.total_failures if aggregate else 0)
    duration = float(aggregate.total_duration_ms if aggregate else 0.0)
    return {
        "provider": provider,
        "configured": configured,
        "requests": requests,
        "successes": successes,
        "failures": failures,
        "success_rate": round(successes / requests, 3) if requests else None,
        "average_duration_ms": round(duration / requests, 2) if requests else None,
        "last_attempt_at": aggregate.last_attempt_at if aggregate else None,
        "last_success_at": aggregate.last_success_at if aggregate else None,
        "last_failure_at": aggregate.last_failure_at if aggregate else None,
    }


def _bump_aggregate(
    aggregate: AiGenerationMetricAggregate,
    *,
    now: float,
    success: bool,
    duration_ms: float,
) -> None:
    aggregate.total_requests = int(aggregate.total_requests or 0) + 1
    if success:
        aggregate.total_successes = int(aggregate.total_successes or 0) + 1
        aggregate.last_success_at = now
    else:
        aggregate.total_failures = int(aggregate.total_failures or 0) + 1
        aggregate.last_failure_at = now
    aggregate.total_duration_ms = float(aggregate.total_duration_ms or 0.0) + duration_ms
    aggregate.last_attempt_at = now


def _aggregate_upsert_stmt(
    *, scope: str, provider: str | None, model: str | None,
    now: float, success: bool, duration_ms: float,
):
    """Postgres atomic upsert that increments an aggregate without a lossy RMW."""
    from sqlalchemy.dialects.postgresql import insert as pg_insert

    tbl = AiGenerationMetricAggregate
    key = _metric_key(scope, provider, model)
    stmt = pg_insert(tbl).values(
        metric_key=key,
        scope=scope,
        provider=provider,
        model=model,
        total_requests=1,
        total_successes=1 if success else 0,
        total_failures=0 if success else 1,
        total_duration_ms=duration_ms,
        last_attempt_at=now,
        last_success_at=now if success else None,
        last_failure_at=None if success else now,
    )
    set_ = {
        "total_requests": tbl.total_requests + 1,
        "total_successes": tbl.total_successes + (1 if success else 0),
        "total_failures": tbl.total_failures + (0 if success else 1),
        "total_duration_ms": tbl.total_duration_ms + duration_ms,
        "last_attempt_at": now,
    }
    if success:
        set_["last_success_at"] = now
    else:
        set_["last_failure_at"] = now
    return stmt.on_conflict_do_update(index_elements=[tbl.metric_key], set_=set_)


def _session_is_postgres(session: AsyncSession) -> bool:
    try:
        return session.get_bind().dialect.name == "postgresql"
    except Exception:
        return False


async def _get_or_create_aggregate(
    session: AsyncSession,
    *,
    scope: str,
    provider: str | None = None,
    model: str | None = None,
) -> AiGenerationMetricAggregate:
    key = _metric_key(scope, provider, model)
    aggregate = await session.get(AiGenerationMetricAggregate, key)
    if aggregate is None:
        aggregate = AiGenerationMetricAggregate(
            metric_key=key,
            scope=scope,
            provider=provider,
            model=model,
        )
        session.add(aggregate)
    return aggregate


async def record_ai_generation_metric(
    *,
    provider: str,
    model: str,
    credential_id: str | None = None,
    schema_name: str | None,
    feature_name: str | None,
    routing_profile: str | None = None,
    requested_capabilities: Iterable[str] | None = None,
    structured_output_mode: str | None = None,
    fallback_rank: int | None = None,
    failure_kind: str | None = None,
    cooldown_until: float | None = None,
    quota_headers: dict[str, str] | None = None,
    success: bool,
    duration_ms: float,
    error: str | None = None,
    usage_payload: dict[str, Any] | None = None,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> bool:
    if not _enabled(session_factory):
        return False
    now = time.time()
    try:
        async with _factory(session_factory)() as session:
            session.add(
                AiGenerationMetricEvent(
                    event_at=now,
                    provider=provider,
                    credential_id=credential_id,
                    model=model,
                    schema_name=schema_name,
                    feature_name=feature_name,
                    routing_profile=routing_profile,
                    requested_capabilities=sorted(requested_capabilities or []),
                    structured_output_mode=structured_output_mode,
                    fallback_rank=fallback_rank,
                    failure_kind=failure_kind,
                    cooldown_until=cooldown_until,
                    quota_headers=quota_headers or {},
                    success=success,
                    duration_ms=duration_ms,
                    error=error[:500] if error else None,
                    usage_payload=usage_payload or {},
                )
            )
            scopes = (
                ("total", None, None),
                ("provider", provider, None),
                ("model", provider, model),
            )
            if _session_is_postgres(session):
                # Atomic per-scope increment so concurrent fire-and-forget writers
                # (many greenlets across worker processes) never lose increments
                # or 500 on a first-touch PK collision.
                for scope, scope_provider, scope_model in scopes:
                    await session.execute(
                        _aggregate_upsert_stmt(
                            scope=scope,
                            provider=scope_provider,
                            model=scope_model,
                            now=now,
                            success=success,
                            duration_ms=duration_ms,
                        )
                    )
            else:
                for scope, scope_provider, scope_model in scopes:
                    aggregate = await _get_or_create_aggregate(
                        session,
                        scope=scope,
                        provider=scope_provider,
                        model=scope_model,
                    )
                    _bump_aggregate(
                        aggregate,
                        now=now,
                        success=success,
                        duration_ms=duration_ms,
                    )
            await session.commit()
        return True
    except Exception as exc:
        logger.debug("durable_ai_generation_metric_record_failed", error=str(exc))
        return False


async def load_ai_generation_metrics(
    *,
    configured_by_provider: dict[str, bool],
    providers: Sequence[str],
    event_limit: int = 10,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> dict[str, Any] | None:
    if not _enabled(session_factory):
        return None
    try:
        async with _factory(session_factory)() as session:
            aggregate_rows = (
                await session.execute(select(AiGenerationMetricAggregate))
            ).scalars().all()
            aggregates = {row.metric_key: row for row in aggregate_rows}
            events = (
                await session.execute(
                    select(AiGenerationMetricEvent)
                    .order_by(AiGenerationMetricEvent.event_at.desc())
                    .limit(event_limit)
                )
            ).scalars().all()

        total = aggregates.get("total")
        if total is None and not events:
            return None

        total_requests = int(total.total_requests if total else 0)
        total_successes = int(total.total_successes if total else 0)
        total_failures = int(total.total_failures if total else 0)
        total_duration = float(total.total_duration_ms if total else 0.0)
        return {
            "source": "database",
            "total_requests": total_requests,
            "total_successes": total_successes,
            "total_failures": total_failures,
            "success_rate": round(total_successes / total_requests, 3)
            if total_requests
            else None,
            "average_duration_ms": round(total_duration / total_requests, 2)
            if total_requests
            else None,
            "last_attempt_at": total.last_attempt_at if total else None,
            "last_success_at": total.last_success_at if total else None,
            "last_failure_at": total.last_failure_at if total else None,
            "providers": [
                _aggregate_payload(
                    aggregates.get(_metric_key("provider", provider)),
                    provider=provider,
                    configured=configured_by_provider.get(provider, False),
                )
                for provider in providers
            ],
            "recent_events": [_event_to_payload(event) for event in events],
        }
    except Exception as exc:
        logger.debug("durable_ai_generation_metrics_load_failed", error=str(exc))
        return None


async def persist_ai_alert(
    alert: dict[str, Any],
    *,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> bool:
    if not _enabled(session_factory):
        return False
    alert_id = str(alert.get("id") or "")
    if not alert_id:
        return False
    try:
        async with _factory(session_factory)() as session:
            row = await session.get(AiAdminAlert, alert_id)
            if row is None:
                row = AiAdminAlert(alert_id=alert_id)
                session.add(row)
                was_acknowledged = False
            else:
                was_acknowledged = row.acknowledged
            row.alert_type = str(alert.get("type") or "")
            row.provider = str(alert.get("provider") or "")
            row.model = str(alert.get("model") or "")
            row.error = str(alert.get("error") or "")
            row.timestamp = float(alert.get("timestamp") or time.time())
            row.acknowledged = was_acknowledged or bool(alert.get("acknowledged") or False)
            payload = dict(alert)
            payload["acknowledged"] = row.acknowledged
            row.payload = payload
            await session.commit()
        return True
    except Exception as exc:
        logger.debug("durable_ai_alert_persist_failed", alert_id=alert_id, error=str(exc))
        return False


async def list_ai_alerts(
    *,
    limit: int = 50,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> list[dict[str, Any]]:
    if not _enabled(session_factory):
        return []
    try:
        raw_limit = max(limit, min(limit * 5, 500))
        async with _factory(session_factory)() as session:
            rows = (
                await session.execute(
                    select(AiAdminAlert).order_by(AiAdminAlert.timestamp.desc()).limit(raw_limit)
                )
            ).scalars().all()
        grouped_rows: dict[tuple[str, str, str, str], tuple[AiAdminAlert, int]] = {}
        for row in rows:
            key = (row.alert_type, row.provider, row.model, row.error)
            if key in grouped_rows:
                representative, count = grouped_rows[key]
                grouped_rows[key] = (representative, count + 1)
            else:
                grouped_rows[key] = (row, 1)

        alerts = []
        for row, duplicate_count in grouped_rows.values():
            if len(alerts) >= limit:
                break
            payload = dict(row.payload or {})
            payload.update(
                {
                    "id": row.alert_id,
                    "type": row.alert_type,
                    "provider": row.provider,
                    "model": row.model,
                    "error": row.error,
                    "timestamp": row.timestamp,
                    "acknowledged": row.acknowledged,
                    "duplicate_count": duplicate_count,
                }
            )
            alerts.append(payload)
        return alerts
    except Exception as exc:
        logger.debug("durable_ai_alerts_list_failed", error=str(exc))
        return []


async def acknowledge_ai_alert(
    alert_id: str,
    *,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> bool:
    if not _enabled(session_factory):
        return False
    try:
        async with _factory(session_factory)() as session:
            row = await session.get(AiAdminAlert, alert_id)
            if row is None:
                return False
            row.acknowledged = True
            payload = dict(row.payload or {})
            payload["acknowledged"] = True
            row.payload = payload
            await session.commit()
            return True
    except Exception as exc:
        logger.debug("durable_ai_alert_acknowledge_failed", alert_id=alert_id, error=str(exc))
        return False
