"""Free-aware AI model registry.

The registry stores normalized model records rather than provider-specific
string lists. Routing code can then decide whether a model is free enough for
the active deployment policy, while admin code can explain why.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any

from llm_gateway.settings import gateway_settings as settings
from llm_gateway._host import (
    get_logger,
    get_runtime_state,
    redact_sensitive_string,
    set_runtime_state,
)

logger = get_logger(__name__)

MODEL_REGISTRY_REDIS_KEY = "ai:model_registry:v2"
MODEL_REGISTRY_TTL_SECONDS = 24 * 60 * 60
QUARANTINED_MODELS_REDIS_KEY = "ai:model_quarantine:v1"
QUARANTINED_MODELS_TTL_SECONDS = 7 * 24 * 60 * 60


class FreeStatus(str, Enum):
    EXPLICIT_FREE = "explicit_free"
    ACCOUNT_QUOTA_FREE = "account_quota_free"
    PLAN_ALLOWLIST_FREE = "plan_allowlist_free"
    UNKNOWN = "unknown"


class AvailabilityStatus(str, Enum):
    AVAILABLE = "available"
    RATE_LIMITED = "rate_limited"
    QUOTA_EXHAUSTED = "quota_exhausted"
    AUTH_FAILED = "auth_failed"
    CAPABILITY_MISMATCH = "capability_mismatch"
    PROVIDER_ERROR = "provider_error"
    MANUALLY_DISABLED = "manually_disabled"
    UNKNOWN = "unknown"


class CertificationStatus(str, Enum):
    UNCERTIFIED = "uncertified"
    CERTIFIED = "certified"
    FAILED = "failed"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class ProviderModelRecord:
    provider: str
    model_id: str
    display_name: str | None
    capabilities: set[str]
    context_window: int | None
    free_status: FreeStatus
    free_reason: str
    source: str
    last_seen_at: float
    rate_limit_tier: str | None = None
    disabled_reason: str | None = None
    input_modalities: set[str] = field(default_factory=lambda: {"text"})
    output_modalities: set[str] = field(default_factory=lambda: {"text"})
    native_response_formats: set[str] = field(default_factory=set)
    max_output_tokens: int | None = None
    supports_streaming: bool = False
    supports_tools: bool = False
    last_success_at: float | None = None
    last_failure_at: float | None = None
    last_failure_kind: str | None = None
    availability_status: AvailabilityStatus = AvailabilityStatus.UNKNOWN
    provider_metadata: dict[str, Any] = field(default_factory=dict)
    route_id: str | None = None
    route_label: str | None = None
    quality_score: float | None = None
    quality_source: str | None = None
    quality_updated_at: float | None = None
    certification_status: CertificationStatus = CertificationStatus.UNCERTIFIED
    certified_at: float | None = None
    certification_error_kind: str | None = None

    @property
    def routing_key(self) -> str:
        return self.route_id or self.model_id

    @property
    def quarantine_key(self) -> str:
        return f"{self.provider}:{self.routing_key}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model_id": self.model_id,
            "display_name": self.display_name,
            "capabilities": sorted(self.capabilities),
            "context_window": self.context_window,
            "free_status": self.free_status.value,
            "free_reason": self.free_reason,
            "source": self.source,
            "last_seen_at": self.last_seen_at,
            "rate_limit_tier": self.rate_limit_tier,
            "disabled_reason": self.disabled_reason,
            "input_modalities": sorted(self.input_modalities),
            "output_modalities": sorted(self.output_modalities),
            "native_response_formats": sorted(self.native_response_formats),
            "max_output_tokens": self.max_output_tokens,
            "supports_streaming": self.supports_streaming,
            "supports_tools": self.supports_tools,
            "last_success_at": self.last_success_at,
            "last_failure_at": self.last_failure_at,
            "last_failure_kind": self.last_failure_kind,
            "availability_status": self.availability_status.value,
            "provider_metadata": self.provider_metadata,
            "route_id": self.route_id,
            "route_label": self.route_label,
            "quality_score": self.quality_score,
            "quality_source": self.quality_source,
            "quality_updated_at": self.quality_updated_at,
            "certification_status": self.certification_status.value,
            "certified_at": self.certified_at,
            "certification_error_kind": self.certification_error_kind,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ProviderModelRecord":
        free_status_value = payload.get("free_status") or FreeStatus.UNKNOWN
        availability_value = payload.get("availability_status") or AvailabilityStatus.UNKNOWN
        certification_value = payload.get("certification_status") or CertificationStatus.UNCERTIFIED
        return cls(
            provider=str(payload["provider"]),
            model_id=str(payload["model_id"]),
            display_name=payload.get("display_name"),
            capabilities=set(payload.get("capabilities") or []),
            context_window=payload.get("context_window"),
            free_status=FreeStatus(free_status_value),
            free_reason=str(payload.get("free_reason") or "not classified"),
            source=str(payload.get("source") or "unknown"),
            last_seen_at=float(payload.get("last_seen_at") or 0),
            rate_limit_tier=payload.get("rate_limit_tier"),
            disabled_reason=payload.get("disabled_reason"),
            input_modalities=set(payload.get("input_modalities") or ["text"]),
            output_modalities=set(payload.get("output_modalities") or ["text"]),
            native_response_formats=set(payload.get("native_response_formats") or []),
            max_output_tokens=payload.get("max_output_tokens"),
            supports_streaming=bool(payload.get("supports_streaming") or False),
            supports_tools=bool(payload.get("supports_tools") or False),
            last_success_at=payload.get("last_success_at"),
            last_failure_at=payload.get("last_failure_at"),
            last_failure_kind=payload.get("last_failure_kind"),
            availability_status=AvailabilityStatus(availability_value),
            provider_metadata=payload.get("provider_metadata") or {},
            route_id=payload.get("route_id"),
            route_label=payload.get("route_label"),
            quality_score=payload.get("quality_score"),
            quality_source=payload.get("quality_source"),
            quality_updated_at=payload.get("quality_updated_at"),
            certification_status=CertificationStatus(certification_value),
            certified_at=payload.get("certified_at"),
            certification_error_kind=payload.get("certification_error_kind"),
        )


class ModelRegistry:
    """Fetches, normalizes, caches, and quarantines provider model records."""

    def __init__(self) -> None:
        self._records: dict[str, list[ProviderModelRecord]] = {}
        self._last_refresh: float = 0
        self._refresh_interval = max(1, settings.AI_MODEL_REGISTRY_REFRESH_HOURS) * 3600
        self._quarantined_models: dict[str, dict[str, Any]] = {}
        self._provider_fetch_errors: dict[str, dict[str, Any]] = {}

    @property
    def is_stale(self) -> bool:
        if not self._records:
            return True
        return (time.time() - self._last_refresh) > self._refresh_interval

    @property
    def last_refresh_at(self) -> float | None:
        return self._last_refresh or None

    def get_records(self, provider: str | None = None) -> list[ProviderModelRecord]:
        if provider:
            return list(self._records.get(provider, []))
        records: list[ProviderModelRecord] = []
        for provider_records in self._records.values():
            records.extend(provider_records)
        return records

    def provider_fetch_errors(self) -> dict[str, dict[str, Any]]:
        return dict(self._provider_fetch_errors)

    @staticmethod
    def _deduplicate_records(
        records: list[ProviderModelRecord],
    ) -> list[ProviderModelRecord]:
        seen: set[tuple[str, str]] = set()
        deduplicated: list[ProviderModelRecord] = []
        for record in records:
            key = (record.provider, record.routing_key)
            if key in seen:
                continue
            seen.add(key)
            deduplicated.append(record)
        return deduplicated

    async def load_from_redis(self) -> bool:
        """Load v2 records from Redis. Legacy v1 model-list payloads are ignored."""
        try:
            from llm_gateway._host import redis_client

            payload = await get_runtime_state(MODEL_REGISTRY_REDIS_KEY)
            if payload:
                try:
                    await redis_client.set(
                        MODEL_REGISTRY_REDIS_KEY,
                        json.dumps(payload),
                        ex=MODEL_REGISTRY_TTL_SECONDS,
                    )
                except Exception as exc:
                    logger.debug("model_registry_redis_warm_failed", error=str(exc))
            else:
                raw = await redis_client.get(MODEL_REGISTRY_REDIS_KEY)
                if not raw:
                    return False
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8")
                payload = json.loads(raw)
                try:
                    await redis_client.set(
                        MODEL_REGISTRY_REDIS_KEY, raw, ex=MODEL_REGISTRY_TTL_SECONDS
                    )
                except Exception as exc:
                    logger.debug("model_registry_redis_touch_failed", error=str(exc))
                await set_runtime_state(
                    MODEL_REGISTRY_REDIS_KEY,
                    payload,
                    ttl_seconds=MODEL_REGISTRY_TTL_SECONDS,
                )
            if "records" not in payload:
                return False
            cached_at = float(payload.get("cached_at") or 0)
            if time.time() - cached_at > self._refresh_interval:
                return False
            records = [
                ProviderModelRecord.from_dict(item)
                for item in payload.get("records") or []
                if isinstance(item, dict)
            ]
            records = self._deduplicate_records(records)
            if not records:
                return False
            self._records = self._group_records(records)
            self._last_refresh = cached_at
            provider_fetch_errors = payload.get("provider_fetch_errors")
            if isinstance(provider_fetch_errors, dict):
                self._provider_fetch_errors = {
                    str(provider): data
                    for provider, data in provider_fetch_errors.items()
                    if isinstance(data, dict)
                }
            await self._load_quarantine()
            logger.info(
                "model_registry_loaded_from_redis",
                providers=list(self._records.keys()),
                record_count=len(records),
            )
            return True
        except Exception as exc:
            logger.debug("model_registry_redis_load_failed", error=str(exc))
            return False

    async def _persist_to_redis(self) -> None:
        try:
            from llm_gateway._host import redis_client

            payload = {
                "cached_at": self._last_refresh or time.time(),
                "records": [record.to_dict() for record in self.get_records()],
                "provider_fetch_errors": self._provider_fetch_errors,
            }
            await set_runtime_state(
                MODEL_REGISTRY_REDIS_KEY,
                payload,
                ttl_seconds=MODEL_REGISTRY_TTL_SECONDS,
            )
            await redis_client.set(
                MODEL_REGISTRY_REDIS_KEY,
                json.dumps(payload),
                ex=MODEL_REGISTRY_TTL_SECONDS,
            )
        except Exception as exc:
            logger.debug("model_registry_redis_persist_failed", error=str(exc))

    async def _load_quarantine(self) -> None:
        try:
            from llm_gateway._host import redis_client

            data = await get_runtime_state(QUARANTINED_MODELS_REDIS_KEY)
            if isinstance(data, dict) and data:
                self._quarantined_models = data
                try:
                    await redis_client.set(
                        QUARANTINED_MODELS_REDIS_KEY,
                        json.dumps(data),
                        ex=QUARANTINED_MODELS_TTL_SECONDS,
                    )
                except Exception as exc:
                    logger.debug("model_quarantine_warm_failed", error=str(exc))
                return
            raw = await redis_client.get(QUARANTINED_MODELS_REDIS_KEY)
            if raw:
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8")
                data = json.loads(raw)
                if isinstance(data, dict):
                    self._quarantined_models = data
                    await set_runtime_state(
                        QUARANTINED_MODELS_REDIS_KEY,
                        data,
                        ttl_seconds=QUARANTINED_MODELS_TTL_SECONDS,
                    )
                    return
        except Exception as exc:
            logger.debug("model_quarantine_load_failed", error=str(exc))

    async def _persist_quarantine(self) -> None:
        try:
            from llm_gateway._host import redis_client

            await set_runtime_state(
                QUARANTINED_MODELS_REDIS_KEY,
                self._quarantined_models,
                ttl_seconds=QUARANTINED_MODELS_TTL_SECONDS,
            )
            await redis_client.set(
                QUARANTINED_MODELS_REDIS_KEY,
                json.dumps(self._quarantined_models),
                ex=QUARANTINED_MODELS_TTL_SECONDS,
            )
        except Exception as exc:
            logger.debug("model_quarantine_persist_failed", error=str(exc))

    async def quarantine_model(self, provider: str, model_id: str, *, reason: str) -> None:
        key = f"{provider}:{model_id}"
        self._quarantined_models[key] = {
            "provider": provider,
            "model_id": model_id,
            "reason": reason,
            "quarantined_at": time.time(),
        }
        self._records[provider] = [
            record
            for record in self._records.get(provider, [])
            if record.model_id != model_id and record.routing_key != model_id
        ]
        await self._persist_to_redis()
        await self._persist_quarantine()

    async def clear_quarantine(self, provider: str, model_id: str) -> bool:
        removed = self._quarantined_models.pop(f"{provider}:{model_id}", None) is not None
        if removed:
            await self._persist_quarantine()
        return removed

    def is_quarantined(self, provider: str, model_id: str) -> bool:
        return f"{provider}:{model_id}" in self._quarantined_models

    def quarantine_snapshot(self) -> dict[str, dict[str, Any]]:
        return dict(self._quarantined_models)

    async def refresh_all(self) -> dict[str, list[ProviderModelRecord]]:
        """Refresh model records from all configured provider adapters."""
        await self._load_quarantine()

        from llm_gateway.engine.providers.all import configured_adapters

        adapters = configured_adapters()
        if not adapters:
            self._records = {}
            self._last_refresh = time.time()
            await self._persist_to_redis()
            return {}

        gathered = await asyncio.gather(
            *(adapter.records() for adapter in adapters),
            return_exceptions=True,
        )
        records: list[ProviderModelRecord] = []
        next_records_by_provider: dict[str, list[ProviderModelRecord]] = {}
        for adapter, result in zip(adapters, gathered):
            if isinstance(result, Exception):
                self._provider_fetch_errors[adapter.provider] = {
                    "provider": adapter.provider,
                    # Redact before storing: this dict is persisted to durable
                    # RuntimeState (DB + Redis) and returned verbatim in the admin
                    # provider-inventory API, so a credential that leaked into an
                    # error string must never be stored or served in the clear.
                    "error": redact_sensitive_string(str(result)),
                    "failed_at": time.time(),
                }
                logger.warning(
                    "model_registry_fetch_failed",
                    provider=adapter.provider,
                    error=str(result),
                )
                previous = self._records.get(adapter.provider, [])
                if previous:
                    next_records_by_provider[adapter.provider] = previous
                continue
            self._provider_fetch_errors.pop(adapter.provider, None)
            next_records_by_provider[adapter.provider] = list(result)

        for provider_records in next_records_by_provider.values():
            records.extend(provider_records)

        active_records = self._deduplicate_records(
            [
                record
                for record in records
                if not record.disabled_reason
                and not self.is_quarantined(record.provider, record.model_id)
                and not self.is_quarantined(record.provider, record.routing_key)
            ]
        )
        active_records = await self._apply_quality_signals(active_records)
        self._records = self._group_records(active_records)
        self._last_refresh = time.time()
        await self._persist_to_redis()

        logger.info(
            "model_registry_fetched",
            providers={provider: len(items) for provider, items in self._records.items()},
        )
        return self._records

    async def _apply_quality_signals(
        self, records: list[ProviderModelRecord]
    ) -> list[ProviderModelRecord]:
        if not records:
            return records
        try:
            from llm_gateway.engine.model_quality import model_quality_registry

            signals = await model_quality_registry.refresh()
        except Exception as exc:
            logger.debug("model_quality_refresh_failed", error=str(exc))
            return records
        if not signals:
            return records
        updated: list[ProviderModelRecord] = []
        for record in records:
            signal = model_quality_registry.best_signal_for(record, signals=signals)
            if not signal:
                updated.append(record)
                continue
            updated.append(
                replace(
                    record,
                    quality_score=signal.quality_score,
                    quality_source=signal.source,
                    quality_updated_at=signal.updated_at,
                )
            )
        return updated

    @staticmethod
    def _group_records(
        records: list[ProviderModelRecord],
    ) -> dict[str, list[ProviderModelRecord]]:
        grouped: dict[str, list[ProviderModelRecord]] = {}
        for record in records:
            grouped.setdefault(record.provider, []).append(record)
        return grouped

    def apply_disabled_reason(
        self,
        record: ProviderModelRecord,
        *,
        reason: str | None,
    ) -> ProviderModelRecord:
        return replace(record, disabled_reason=reason)


model_registry = ModelRegistry()
