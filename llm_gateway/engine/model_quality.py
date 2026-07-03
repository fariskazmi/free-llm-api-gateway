"""Server-side model quality enrichment from Artificial Analysis."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, replace
from typing import Any

import httpx

from llm_gateway.settings import gateway_settings as settings
from llm_gateway._host import get_logger, get_runtime_state, set_runtime_state
from llm_gateway.engine.model_registry import ProviderModelRecord

logger = get_logger(__name__)

MODEL_QUALITY_REDIS_KEY = "ai:model_quality:v1"
MODEL_QUALITY_TTL_SECONDS = 7 * 24 * 60 * 60
ARTIFICIAL_ANALYSIS_MODELS_URL = (
    "https://artificialanalysis.ai/api/v2/data/llms/models"
)


def _normalize_alias(value: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", "-", (value or "").strip().lower()).strip("-")


def _first_float(*values: Any) -> float | None:
    for value in values:
        if value is None:
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return None


@dataclass(frozen=True)
class ModelQualitySignal:
    source: str
    source_model_id: str
    display_name: str | None
    aliases: set[str]
    quality_score: float
    updated_at: float
    intelligence_index: float | None = None
    coding_index: float | None = None
    output_tokens_per_second: float | None = None
    time_to_first_token_seconds: float | None = None
    input_price_per_million: float | None = None
    output_price_per_million: float | None = None
    attribution: dict[str, Any] | None = None
    is_stale: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "source_model_id": self.source_model_id,
            "display_name": self.display_name,
            "aliases": sorted(self.aliases),
            "quality_score": self.quality_score,
            "updated_at": self.updated_at,
            "intelligence_index": self.intelligence_index,
            "coding_index": self.coding_index,
            "output_tokens_per_second": self.output_tokens_per_second,
            "time_to_first_token_seconds": self.time_to_first_token_seconds,
            "input_price_per_million": self.input_price_per_million,
            "output_price_per_million": self.output_price_per_million,
            "attribution": self.attribution or {},
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any], *, stale: bool = False) -> "ModelQualitySignal":
        aliases = {str(alias) for alias in payload.get("aliases") or [] if alias}
        return cls(
            source=str(payload.get("source") or "artificial_analysis"),
            source_model_id=str(payload.get("source_model_id") or payload.get("id") or ""),
            display_name=payload.get("display_name"),
            aliases=aliases,
            quality_score=float(payload.get("quality_score") or 0.0),
            updated_at=float(payload.get("updated_at") or 0.0),
            intelligence_index=_first_float(payload.get("intelligence_index")),
            coding_index=_first_float(payload.get("coding_index")),
            output_tokens_per_second=_first_float(payload.get("output_tokens_per_second")),
            time_to_first_token_seconds=_first_float(
                payload.get("time_to_first_token_seconds")
            ),
            input_price_per_million=_first_float(payload.get("input_price_per_million")),
            output_price_per_million=_first_float(payload.get("output_price_per_million")),
            attribution=payload.get("attribution") if isinstance(payload.get("attribution"), dict) else {},
            is_stale=stale,
        )


class ArtificialAnalysisClient:
    """Fetches and caches Artificial Analysis model quality signals server-side."""

    def __init__(self) -> None:
        self._signals: list[ModelQualitySignal] = []
        self._last_refresh: float = 0.0
        self._refresh_interval = max(1, settings.AI_QUALITY_REFRESH_HOURS) * 3600

    async def refresh(self, redis_client: Any | None = None) -> list[ModelQualitySignal]:
        cached = await self.load_from_redis(redis_client=redis_client, allow_stale=True)
        if not settings.ARTIFICIAL_ANALYSIS_API_KEY.strip():
            self._signals = cached
            return self._signals
        try:
            signals = await self.fetch_signals()
        except Exception as exc:
            logger.debug("artificial_analysis_fetch_failed", error=str(exc))
            self._signals = [replace(signal, is_stale=True) for signal in cached]
            return self._signals
        if signals:
            self._signals = signals
            self._last_refresh = time.time()
            await self.persist_to_redis(signals, redis_client=redis_client)
        elif cached:
            self._signals = cached
        return self._signals

    async def fetch_signals(self) -> list[ModelQualitySignal]:
        timeout = httpx.Timeout(connect=10, read=30, write=10, pool=10)
        headers = {
            "x-api-key": settings.ARTIFICIAL_ANALYSIS_API_KEY.strip(),
            "Accept": "application/json",
        }
        async with httpx.AsyncClient(timeout=timeout, headers=headers) as client:
            response = await client.get(ARTIFICIAL_ANALYSIS_MODELS_URL)
            response.raise_for_status()
        return self._normalize_payload(response.json())

    async def load_from_redis(
        self,
        *,
        redis_client: Any | None = None,
        allow_stale: bool = False,
    ) -> list[ModelQualitySignal]:
        try:
            if redis_client is None:
                from llm_gateway._host import redis_client as shared_redis_client

                redis_client = shared_redis_client
            payload = await get_runtime_state(
                MODEL_QUALITY_REDIS_KEY,
                allow_expired=allow_stale,
            )
            if payload:
                try:
                    await redis_client.set(
                        MODEL_QUALITY_REDIS_KEY,
                        json.dumps(payload),
                        ex=MODEL_QUALITY_TTL_SECONDS,
                    )
                except Exception as exc:
                    logger.debug("model_quality_cache_warm_failed", error=str(exc))
            else:
                raw = await redis_client.get(MODEL_QUALITY_REDIS_KEY)
                if not raw:
                    return []
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8")
                payload = json.loads(raw)
                await set_runtime_state(
                    MODEL_QUALITY_REDIS_KEY,
                    payload,
                    ttl_seconds=MODEL_QUALITY_TTL_SECONDS,
                )
            cached_at = float(payload.get("cached_at") or 0.0)
            is_stale = time.time() - cached_at > self._refresh_interval
            if is_stale and not allow_stale:
                return []
            signals = [
                ModelQualitySignal.from_dict(item, stale=is_stale)
                for item in payload.get("signals") or []
                if isinstance(item, dict)
            ]
            if signals:
                self._signals = signals
                self._last_refresh = cached_at
            return signals
        except Exception as exc:
            logger.debug("model_quality_cache_load_failed", error=str(exc))
            return []

    async def persist_to_redis(
        self,
        signals: list[ModelQualitySignal],
        *,
        redis_client: Any | None = None,
    ) -> None:
        try:
            if redis_client is None:
                from llm_gateway._host import redis_client as shared_redis_client

                redis_client = shared_redis_client
            payload = {
                "cached_at": time.time(),
                "signals": [signal.to_dict() for signal in signals],
            }
            await set_runtime_state(
                MODEL_QUALITY_REDIS_KEY,
                payload,
                ttl_seconds=MODEL_QUALITY_TTL_SECONDS,
            )
            await redis_client.set(
                MODEL_QUALITY_REDIS_KEY,
                json.dumps(payload),
                ex=MODEL_QUALITY_TTL_SECONDS,
            )
        except Exception as exc:
            logger.debug("model_quality_cache_persist_failed", error=str(exc))

    def best_signal_for(
        self,
        record: ProviderModelRecord,
        *,
        signals: list[ModelQualitySignal] | None = None,
    ) -> ModelQualitySignal | None:
        record_aliases = {
            record.model_id,
            record.display_name or "",
            record.route_id or "",
            record.route_label or "",
            record.model_id.split(":", 1)[0],
            record.model_id.split("@", 1)[0],
        }
        normalized = {_normalize_alias(alias) for alias in record_aliases if alias}
        exact = {alias.strip().lower() for alias in record_aliases if alias}
        best: ModelQualitySignal | None = None
        for signal in signals or self._signals:
            signal_aliases = set()
            for alias in signal.aliases | {signal.source_model_id, signal.display_name or ""}:
                if not alias:
                    continue
                signal_aliases.add(alias.strip().lower())
                signal_aliases.add(_normalize_alias(alias))
            if exact & signal_aliases or normalized & signal_aliases:
                if best is None or signal.quality_score > best.quality_score:
                    best = signal
        return best

    def _normalize_payload(self, payload: Any) -> list[ModelQualitySignal]:
        if isinstance(payload, list):
            items = payload
        elif isinstance(payload, dict):
            items = (
                payload.get("data")
                or payload.get("models")
                or payload.get("results")
                or payload.get("items")
                or []
            )
        else:
            items = []
        return [
            signal
            for item in items
            if isinstance(item, dict)
            for signal in [self._normalize_item(item)]
            if signal is not None
        ]

    def _normalize_item(self, raw: dict[str, Any]) -> ModelQualitySignal | None:
        model_id = str(
            raw.get("id")
            or raw.get("model_id")
            or raw.get("slug")
            or raw.get("name")
            or raw.get("model")
            or ""
        ).strip()
        display_name = raw.get("name") or raw.get("display_name") or raw.get("model_name")
        aliases = {
            str(value)
            for value in (
                model_id,
                display_name,
                raw.get("slug"),
                raw.get("model"),
                raw.get("model_id"),
            )
            if value
        }
        aliases.update({_normalize_alias(alias) for alias in list(aliases)})
        intelligence = _first_float(
            raw.get("intelligence_index"),
            raw.get("quality_score"),
            raw.get("Artificial Analysis Intelligence Index"),
            raw.get("artificial_analysis_intelligence_index"),
            raw.get("aa_intelligence_index"),
            (raw.get("evaluations") or {}).get("artificial_analysis_intelligence_index")
            if isinstance(raw.get("evaluations"), dict)
            else None,
        )
        coding = _first_float(
            raw.get("coding_index"),
            raw.get("code_index"),
            (raw.get("evaluations") or {}).get("artificial_analysis_coding_index")
            if isinstance(raw.get("evaluations"), dict)
            else None,
        )
        pricing = raw.get("pricing") if isinstance(raw.get("pricing"), dict) else {}
        quality = intelligence if intelligence is not None else coding
        if quality is None:
            return None
        return ModelQualitySignal(
            source="artificial_analysis",
            source_model_id=model_id,
            display_name=str(display_name) if display_name else None,
            aliases=aliases,
            quality_score=quality,
            intelligence_index=intelligence,
            coding_index=coding,
            output_tokens_per_second=_first_float(
                raw.get("output_tokens_per_second"),
                raw.get("output_speed"),
                raw.get("tokens_per_second"),
                raw.get("median_output_tokens_per_second"),
            ),
            time_to_first_token_seconds=_first_float(
                raw.get("time_to_first_token_seconds"),
                raw.get("ttft"),
                raw.get("median_time_to_first_token_seconds"),
                raw.get("median_time_to_first_answer_token"),
            ),
            input_price_per_million=_first_float(
                raw.get("input_price_per_million"),
                raw.get("price_1m_input_tokens"),
                pricing.get("price_1m_input_tokens"),
            ),
            output_price_per_million=_first_float(
                raw.get("output_price_per_million"),
                raw.get("price_1m_output_tokens"),
                pricing.get("price_1m_output_tokens"),
            ),
            updated_at=time.time(),
            attribution={
                "name": "Artificial Analysis",
                "url": "https://artificialanalysis.ai/",
            },
        )


model_quality_registry = ArtificialAnalysisClient()
