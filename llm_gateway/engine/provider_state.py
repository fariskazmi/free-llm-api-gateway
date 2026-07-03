"""Durable provider-state helpers for ModelPool routing."""

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from llm_gateway.settings import gateway_settings as settings
from llm_gateway._host import AiProviderState, get_worker_session_factory
from llm_gateway.engine.model_registry import AvailabilityStatus

AI_PROVIDER_STATE_REDIS_KEY = "ai:provider_state:v1"
AI_PROVIDER_STATE_TTL_SECONDS = 7 * 24 * 60 * 60
AI_PROVIDER_STATE_REFRESH_SECONDS = 5.0


@dataclass(frozen=True)
class ProviderStateSnapshot:
    """Durable runtime state for provider/model routing decisions."""

    provider: str
    credential_id: str | None = None
    model_id: str | None = None
    availability_status: AvailabilityStatus = AvailabilityStatus.UNKNOWN
    failure_kind: str | None = None
    failure_count: int = 0
    cooldown_until: float | None = None
    last_success_at: float | None = None
    last_failure_at: float | None = None
    latency_ewma_ms: float | None = None
    success_ewma: float | None = None
    quota_headers: dict[str, str] = field(default_factory=dict)
    manual_disabled_reason: str | None = None
    probe_status: str | None = None
    probe_at: float | None = None
    schema_mode_success_ewma: dict[str, float] = field(default_factory=dict)

    @property
    def redis_field(self) -> str:
        if self.credential_id:
            return f"{self.provider}|{self.credential_id}|{self.model_id or '*'}"
        return f"{self.provider}|{self.model_id or '*'}"

    @property
    def is_on_cooldown(self) -> bool:
        return bool(self.cooldown_until and self.cooldown_until > time.time())

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "credential_id": self.credential_id,
            "model_id": self.model_id,
            "availability_status": self.availability_status.value,
            "failure_kind": self.failure_kind,
            "failure_count": self.failure_count,
            "cooldown_until": self.cooldown_until,
            "last_success_at": self.last_success_at,
            "last_failure_at": self.last_failure_at,
            "latency_ewma_ms": self.latency_ewma_ms,
            "success_ewma": self.success_ewma,
            "quota_headers": self.quota_headers,
            "manual_disabled_reason": self.manual_disabled_reason,
            "probe_status": self.probe_status,
            "probe_at": self.probe_at,
            "schema_mode_success_ewma": self.schema_mode_success_ewma,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ProviderStateSnapshot":
        status = payload.get("availability_status") or AvailabilityStatus.UNKNOWN
        try:
            availability = AvailabilityStatus(status)
        except ValueError:
            availability = AvailabilityStatus.UNKNOWN

        def optional_float(key: str) -> float | None:
            value = payload.get(key)
            try:
                return float(value) if value is not None else None
            except (TypeError, ValueError):
                return None

        quota_headers = payload.get("quota_headers") or {}
        schema_stats = payload.get("schema_mode_success_ewma") or {}
        return cls(
            provider=str(payload.get("provider") or ""),
            credential_id=payload.get("credential_id") or None,
            model_id=payload.get("model_id") or None,
            availability_status=availability,
            failure_kind=payload.get("failure_kind"),
            failure_count=int(payload.get("failure_count") or 0),
            cooldown_until=optional_float("cooldown_until"),
            last_success_at=optional_float("last_success_at"),
            last_failure_at=optional_float("last_failure_at"),
            latency_ewma_ms=optional_float("latency_ewma_ms"),
            success_ewma=optional_float("success_ewma"),
            quota_headers={
                str(key): str(value) for key, value in quota_headers.items() if value is not None
            }
            if isinstance(quota_headers, dict)
            else {},
            manual_disabled_reason=payload.get("manual_disabled_reason"),
            probe_status=payload.get("probe_status"),
            probe_at=optional_float("probe_at"),
            schema_mode_success_ewma={
                str(key): float(value) for key, value in schema_stats.items() if value is not None
            }
            if isinstance(schema_stats, dict)
            else {},
        )


def provider_state_cache_stale(*, loaded: bool, loaded_at: float) -> bool:
    if not loaded:
        return True
    return (time.time() - loaded_at) > AI_PROVIDER_STATE_REFRESH_SECONDS


def _durable_enabled(
    session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> bool:
    return bool(session_factory is not None or settings.DURABLE_STATE_ENABLED)


def _session_factory(
    session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> async_sessionmaker[AsyncSession]:
    return session_factory or get_worker_session_factory()


def _snapshot_from_row(row: AiProviderState) -> ProviderStateSnapshot:
    return ProviderStateSnapshot.from_dict(
        {
            "provider": row.provider,
            "credential_id": getattr(row, "credential_id", None),
            "model_id": row.model_id,
            "availability_status": row.availability_status,
            "failure_kind": row.failure_kind,
            "failure_count": row.failure_count,
            "cooldown_until": row.cooldown_until,
            "last_success_at": row.last_success_at,
            "last_failure_at": row.last_failure_at,
            "latency_ewma_ms": row.latency_ewma_ms,
            "success_ewma": row.success_ewma,
            "quota_headers": row.quota_headers or {},
            "manual_disabled_reason": row.manual_disabled_reason,
            "probe_status": row.probe_status,
            "probe_at": row.probe_at,
            "schema_mode_success_ewma": row.schema_mode_success_ewma or {},
        }
    )


async def load_provider_state_snapshots_from_db(
    *,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> list[ProviderStateSnapshot]:
    if not _durable_enabled(session_factory):
        return []
    try:
        async with _session_factory(session_factory)() as session:
            rows = (await session.execute(select(AiProviderState))).scalars().all()
        return [_snapshot_from_row(row) for row in rows]
    except Exception:
        return []


async def persist_provider_state_snapshots_to_db(
    snapshots: list[ProviderStateSnapshot],
    *,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> bool:
    if not snapshots or not _durable_enabled(session_factory):
        return False
    try:
        async with _session_factory(session_factory)() as session:
            for snapshot in snapshots:
                row = await session.get(AiProviderState, snapshot.redis_field)
                if row is None:
                    row = AiProviderState(state_key=snapshot.redis_field)
                    session.add(row)
                payload = snapshot.to_dict()
                row.provider = snapshot.provider
                if hasattr(row, "credential_id"):
                    row.credential_id = snapshot.credential_id
                row.model_id = snapshot.model_id
                row.availability_status = str(payload["availability_status"])
                row.failure_kind = snapshot.failure_kind
                row.failure_count = snapshot.failure_count
                row.cooldown_until = snapshot.cooldown_until
                row.last_success_at = snapshot.last_success_at
                row.last_failure_at = snapshot.last_failure_at
                row.latency_ewma_ms = snapshot.latency_ewma_ms
                row.success_ewma = snapshot.success_ewma
                row.quota_headers = dict(snapshot.quota_headers or {})
                row.manual_disabled_reason = snapshot.manual_disabled_reason
                row.probe_status = snapshot.probe_status
                row.probe_at = snapshot.probe_at
                row.schema_mode_success_ewma = dict(snapshot.schema_mode_success_ewma or {})
            await session.commit()
        return True
    except Exception:
        return False


async def delete_provider_state_snapshot_from_db(
    *,
    provider: str,
    credential_id: str | None = None,
    model_id: str | None = None,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> bool:
    if not _durable_enabled(session_factory):
        return False
    field = ProviderStateSnapshot(
        provider=provider,
        credential_id=credential_id,
        model_id=model_id,
    ).redis_field
    try:
        async with _session_factory(session_factory)() as session:
            row = await session.get(AiProviderState, field)
            if row is None:
                return False
            await session.delete(row)
            await session.commit()
            return True
    except Exception:
        return False


async def _warm_provider_state_redis(
    redis_client: Any,
    snapshots: list[ProviderStateSnapshot],
) -> None:
    if not snapshots:
        return
    mapping = {snapshot.redis_field: json.dumps(snapshot.to_dict()) for snapshot in snapshots}
    await asyncio.wait_for(
        redis_client.hset(AI_PROVIDER_STATE_REDIS_KEY, mapping=mapping),
        timeout=0.5,
    )
    await asyncio.wait_for(
        redis_client.expire(
            AI_PROVIDER_STATE_REDIS_KEY,
            AI_PROVIDER_STATE_TTL_SECONDS,
        ),
        timeout=0.5,
    )


async def load_provider_state_snapshots(redis_client: Any, *, logger: Any) -> list[ProviderStateSnapshot]:
    db_snapshots = await load_provider_state_snapshots_from_db()
    if db_snapshots:
        try:
            await _warm_provider_state_redis(redis_client, db_snapshots)
        except Exception as exc:
            logger.debug("ai_provider_state_redis_warm_failed", error=str(exc))
        return db_snapshots

    try:
        raw = await asyncio.wait_for(
            redis_client.hgetall(AI_PROVIDER_STATE_REDIS_KEY),
            timeout=0.5,
        )
    except Exception as exc:
        logger.debug("ai_provider_state_load_failed", error=str(exc))
        return []

    snapshots: list[ProviderStateSnapshot] = []
    for _field, value in (raw or {}).items():
        try:
            if isinstance(value, bytes):
                value = value.decode("utf-8")
            payload = json.loads(value)
            if not isinstance(payload, dict):
                continue
            snapshot = ProviderStateSnapshot.from_dict(payload)
            if snapshot.provider:
                snapshots.append(snapshot)
        except (TypeError, ValueError, json.JSONDecodeError):
            continue
    if snapshots:
        await persist_provider_state_snapshots_to_db(snapshots)
    return snapshots


async def persist_provider_state_snapshots(
    redis_client: Any,
    snapshots: list[ProviderStateSnapshot],
    *,
    logger: Any,
) -> None:
    if not snapshots:
        return
    await persist_provider_state_snapshots_to_db(snapshots)
    mapping = {snapshot.redis_field: json.dumps(snapshot.to_dict()) for snapshot in snapshots}
    try:
        await asyncio.wait_for(
            redis_client.hset(AI_PROVIDER_STATE_REDIS_KEY, mapping=mapping),
            timeout=0.5,
        )
        await asyncio.wait_for(
            redis_client.expire(
                AI_PROVIDER_STATE_REDIS_KEY,
                AI_PROVIDER_STATE_TTL_SECONDS,
            ),
            timeout=0.5,
        )
    except Exception as exc:
        logger.debug("ai_provider_state_persist_failed", error=str(exc))


async def delete_provider_state_snapshot(
    redis_client: Any,
    *,
    provider: str,
    credential_id: str | None = None,
    model_id: str | None = None,
    logger: Any,
) -> None:
    field = ProviderStateSnapshot(
        provider=provider,
        credential_id=credential_id,
        model_id=model_id,
    ).redis_field
    await delete_provider_state_snapshot_from_db(
        provider=provider,
        credential_id=credential_id,
        model_id=model_id,
    )
    try:
        await asyncio.wait_for(
            redis_client.hdel(AI_PROVIDER_STATE_REDIS_KEY, field),
            timeout=0.5,
        )
    except Exception as exc:
        logger.debug("ai_provider_state_delete_failed", error=str(exc))
