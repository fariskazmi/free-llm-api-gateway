"""Generation metric persistence helpers for AI provider calls."""

import asyncio
import json
import time
from typing import Any

from llm_gateway._host import (
    record_ai_generation_metric as record_ai_generation_metric_db,
)

AI_METRICS_REDIS_KEY = "ai:generation_metrics:v1"
AI_METRICS_EVENTS_REDIS_KEY = "ai:generation_events:v1"
AI_METRICS_TTL_SECONDS = 7 * 24 * 60 * 60
AI_METRICS_EVENT_LIMIT = 25


async def record_generation_metric(
    *,
    provider: str,
    model: str,
    credential_id: str | None = None,
    schema_name: str | None,
    feature_name: str | None,
    routing_profile: str | None = None,
    requested_capabilities: set[str] | None = None,
    structured_output_mode: str | None = None,
    fallback_rank: int | None = None,
    failure_kind: str | None = None,
    cooldown_until: float | None = None,
    quota_headers: dict[str, str] | None = None,
    success: bool,
    duration_ms: float,
    error: str | None = None,
    logger: Any,
) -> None:
    """Persist aggregate generation metrics without blocking model fallback."""
    try:
        await record_ai_generation_metric_db(
            provider=provider,
            model=model,
            credential_id=credential_id,
            schema_name=schema_name,
            feature_name=feature_name,
            routing_profile=routing_profile,
            requested_capabilities=requested_capabilities,
            structured_output_mode=structured_output_mode,
            fallback_rank=fallback_rank,
            failure_kind=failure_kind,
            cooldown_until=cooldown_until,
            quota_headers=quota_headers,
            success=success,
            duration_ms=duration_ms,
            error=error,
        )
        from llm_gateway._host import redis_client

        now = time.time()
        status_field = "total_successes" if success else "total_failures"
        provider_status_field = (
            f"provider:{provider}:successes" if success else f"provider:{provider}:failures"
        )
        model_status_field = (
            f"model:{provider}:{model}:successes"
            if success
            else f"model:{provider}:{model}:failures"
        )
        timestamp_mapping = {
            "last_attempt_at": now,
            f"provider:{provider}:last_attempt_at": now,
            f"model:{provider}:{model}:last_attempt_at": now,
        }
        if success:
            timestamp_mapping["last_success_at"] = now
            timestamp_mapping[f"provider:{provider}:last_success_at"] = now
            timestamp_mapping[f"model:{provider}:{model}:last_success_at"] = now
        else:
            timestamp_mapping["last_failure_at"] = now
            timestamp_mapping[f"provider:{provider}:last_failure_at"] = now
            timestamp_mapping[f"model:{provider}:{model}:last_failure_at"] = now

        event = {
            "at": now,
            "provider": provider,
            "credential_id": credential_id,
            "model": model,
            "feature_name": feature_name,
            "routing_profile": routing_profile,
            "requested_capabilities": sorted(requested_capabilities or set()),
            "structured_output_mode": structured_output_mode,
            "fallback_rank": fallback_rank,
            "failure_kind": failure_kind,
            "cooldown_until": cooldown_until,
            "quota_headers": quota_headers or {},
            "schema_name": schema_name,
            "success": success,
            "duration_ms": duration_ms,
            "error": error[:500] if error else None,
        }

        pipeline = redis_client.pipeline(transaction=False)
        pipeline.hincrby(AI_METRICS_REDIS_KEY, "total_requests", 1)
        pipeline.hincrby(AI_METRICS_REDIS_KEY, status_field, 1)
        pipeline.hincrbyfloat(AI_METRICS_REDIS_KEY, "total_duration_ms", duration_ms)
        pipeline.hincrby(AI_METRICS_REDIS_KEY, f"provider:{provider}:requests", 1)
        pipeline.hincrby(AI_METRICS_REDIS_KEY, provider_status_field, 1)
        pipeline.hincrbyfloat(
            AI_METRICS_REDIS_KEY,
            f"provider:{provider}:duration_ms",
            duration_ms,
        )
        pipeline.hincrby(AI_METRICS_REDIS_KEY, f"model:{provider}:{model}:requests", 1)
        pipeline.hincrby(AI_METRICS_REDIS_KEY, model_status_field, 1)
        pipeline.hincrbyfloat(
            AI_METRICS_REDIS_KEY,
            f"model:{provider}:{model}:duration_ms",
            duration_ms,
        )
        pipeline.hset(AI_METRICS_REDIS_KEY, mapping=timestamp_mapping)
        pipeline.expire(AI_METRICS_REDIS_KEY, AI_METRICS_TTL_SECONDS)
        pipeline.lpush(AI_METRICS_EVENTS_REDIS_KEY, json.dumps(event))
        pipeline.ltrim(AI_METRICS_EVENTS_REDIS_KEY, 0, AI_METRICS_EVENT_LIMIT - 1)
        pipeline.expire(AI_METRICS_EVENTS_REDIS_KEY, AI_METRICS_TTL_SECONDS)
        await asyncio.wait_for(pipeline.execute(), timeout=0.5)
    except Exception as exc:
        logger.debug("ai_generation_metric_persist_failed", error=str(exc))
