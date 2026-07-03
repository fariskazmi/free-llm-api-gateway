"""Transport-agnostic request handler — P1 wraps this in FastAPI routes."""

from __future__ import annotations

import logging

from llm_gateway import contract
from llm_gateway.engine.response_parsing import OutputValidationError
from llm_gateway.service import metrics
from llm_gateway.wire import GenerateRequest, WireError, WireGeneration, WireSchemaShim

logger = logging.getLogger(__name__)


async def serve_generate(
    request: GenerateRequest, pool=None, *, consumer: str = metrics.SDK_CONSUMER_LABEL
) -> WireGeneration | WireError:
    """Run one generation and record its P2.4 Prometheus metrics.

    ``consumer`` labels metrics only (never routing/admission): the
    shared-secret ``/v1/generate`` SDK path has no per-caller identity and
    defaults to ``metrics.SDK_CONSUMER_LABEL`` ("primary-app"); the
    OpenAI-compat route passes the authenticated P2.1 consumer's name.
    """
    if pool is None:
        from llm_gateway.engine.model_pool_facade import model_pool
        pool = model_pool
    shim = WireSchemaShim.from_request(request)
    try:
        generation = await pool.generate_with_metadata(
            contents=request.contents,
            response_schema=shim,
            max_retries_per_model=request.max_retries_per_model,
            feature_name=request.feature_name,
            routing_profile=request.routing_profile,
            required_capabilities=set(request.required_capabilities)
            if request.required_capabilities else None,
            preferred_capabilities=set(request.preferred_capabilities)
            if request.preferred_capabilities else None,
            max_output_tokens=request.max_output_tokens,
            timeout_seconds=request.timeout_seconds,
            structured_output_mode=request.structured_output_mode,
            system_instruction=request.system_instruction,
        )
    except contract.AIInventoryWarmingError as exc:
        _record(consumer, "warming")
        return WireError(error_type="AIInventoryWarmingError", message=str(exc))
    except contract.AllModelsExhaustedError as exc:
        _record(consumer, "exhausted")
        return WireError(error_type="AllModelsExhaustedError", message=str(exc))
    except contract.AIConfigurationError as exc:
        _record(consumer, "config_error")
        return WireError(error_type="AIConfigurationError", message=str(exc))
    except OutputValidationError as exc:
        _record(consumer, "validation_error")
        return WireError(error_type="OutputValidationError", message=str(exc))

    result = generation.result
    _record(consumer, "ok", request=request, generation=generation, result=result)
    return WireGeneration(
        text=result if isinstance(result, str) else None,
        parsed=result if not isinstance(result, str) else None,
        provider=generation.provider, model=generation.model,
        attempt=generation.attempt, prompt_hash=generation.prompt_hash,
        schema_name=generation.schema_name, feature_name=generation.feature_name,
        duration_ms=generation.duration_ms, routing_profile=generation.routing_profile,
        structured_output_mode=generation.structured_output_mode,
        fallback_rank=generation.fallback_rank, credential_id=generation.credential_id,
        credential_label=generation.credential_label,
    )


def _record(consumer: str, outcome: str, *, request=None, generation=None, result=None) -> None:
    """P2.4 instrumentation: requests_total/duration/fallback_rank/tokens/cost.

    Fail-open: any bug here is logged and swallowed -- Prometheus recording
    must never break a generation response.
    """
    try:
        if generation is None:
            metrics.requests_total.labels(
                consumer=consumer, provider=metrics.UNATTRIBUTED,
                model=metrics.UNATTRIBUTED, outcome=outcome,
            ).inc()
            return
        metrics.requests_total.labels(
            consumer=consumer, provider=generation.provider,
            model=generation.model, outcome=outcome,
        ).inc()
        metrics.request_duration_seconds.labels(provider=generation.provider).observe(
            generation.duration_ms / 1000.0
        )
        if generation.fallback_rank is not None:
            metrics.fallback_rank.observe(generation.fallback_rank)
        tokens = metrics.estimate_tokens(request.contents, result)
        metrics.estimated_tokens_total.labels(
            consumer=consumer, provider=generation.provider
        ).inc(tokens)
        metrics.cost_avoided_usd_total.labels(provider=generation.provider).inc(
            metrics.cost_avoided_usd(generation.model, tokens)
        )
    except Exception:
        logger.warning("llm_gateway_metrics_record_failed", exc_info=True)
