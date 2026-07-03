"""Prometheus metrics for the LLM gateway service (P2.4).

Deliberately its own ``CollectorRegistry`` -- NOT ``prometheus_client``'s
process-wide default -- so this module's ``/metrics`` surface stays
self-contained as the gateway is extracted into a standalone service (see
LLM_ROUTER_EXTRACTION_PLAN.md): it must expose gateway business metrics only,
never whatever else happens to share the interpreter (the host app's
``src.core.metrics`` HTTP/DB metrics) or the default process/GC collectors
``prometheus_client`` auto-registers on its own global registry.

Every provider integrated here is free-tier by construction (the whole
premise of this router), so ``cost_avoided_usd_total`` is never a real
invoice -- it is a "what this would have cost on a comparable paid tier"
signal, priced off the small static ``_MODEL_RATES_PER_1K_USD`` rate card
below (``DEFAULT_RATE`` for anything not explicitly listed).
"""

from __future__ import annotations

import json
import math
from typing import Any

from prometheus_client import (
    CONTENT_TYPE_LATEST as PROMETHEUS_CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

CONTENT_TYPE_LATEST = PROMETHEUS_CONTENT_TYPE_LATEST

REGISTRY = CollectorRegistry()

# The shared-secret /v1/generate SDK path has no per-caller identity (that
# only exists for the P2.1 consumer registry backing the OpenAI-compat
# surface), so it labels every metric below with this fixed consumer name.
SDK_CONSUMER_LABEL = "primary-app"

# provider/model label value for outcomes that never reach (or aren't
# attributable to) a specific candidate: exhaustion spans every candidate in
# the walk, warming/config errors precede routing entirely.
UNATTRIBUTED = "none"

requests_total = Counter(
    "llm_gateway_requests_total",
    "Generation requests by consumer, provider, model, and outcome",
    ("consumer", "provider", "model", "outcome"),
    registry=REGISTRY,
)

request_duration_seconds = Histogram(
    "llm_gateway_request_duration_seconds",
    "Successful generation duration in seconds, by provider (the engine's "
    "own measured attempt time). Error outcomes have no single attributable "
    "provider and are not observed here.",
    ("provider",),
    buckets=(0.25, 0.5, 1, 2, 5, 10, 30, 60, 120),
    registry=REGISTRY,
)

admission_denials_total = Counter(
    "llm_gateway_admission_denials_total",
    "Admission-controller denials by provider and reason. rpm/rpd/lease come "
    "from the per-dispatch admit() check (including the local-fallback "
    "clamp's analogous rate/concurrency denials, folded into the closest "
    "bucket); breaker/cooldown come from the pre-dispatch blocked() filter.",
    ("provider", "reason"),
    registry=REGISTRY,
)

breaker_open = Gauge(
    "llm_gateway_breaker_open",
    "1 if the admission pre-filter currently considers any checked lane for "
    "this provider tripped or cooling down, else 0. APPROXIMATION: "
    "breaker.py's blocked_lanes() cannot cheaply distinguish a circuit trip "
    "from a write-through rate-limit cooldown, so both fold into this one "
    "signal (see admission/controller.py's _observe_breaker_gauge); it is "
    "per-provider, not per-credential, so multiple lanes for one provider "
    "fold into a single value (1 if any checked lane is blocked).",
    ("provider",),
    registry=REGISTRY,
)

fallback_rank = Histogram(
    "llm_gateway_fallback_rank",
    "Number of candidates tried before a successful generation "
    "(1 = the first candidate succeeded)",
    buckets=tuple(range(13)),
    registry=REGISTRY,
)

estimated_tokens_total = Counter(
    "llm_gateway_estimated_tokens_total",
    "Estimated prompt+completion tokens (ceil(len/4) heuristic, never "
    "metered) by consumer and provider",
    ("consumer", "provider"),
    registry=REGISTRY,
)

cost_avoided_usd_total = Counter(
    "llm_gateway_cost_avoided_usd_total",
    "Estimated USD this generation would have cost on a comparable paid "
    "tier/model, by provider -- a 'what this would have cost elsewhere' "
    "signal, not a real invoice (every routed provider here is free-tier).",
    ("provider",),
    registry=REGISTRY,
)

# Illustrative paid-tier $/1k-token blended (prompt+completion) rate card for
# models that plausibly show up in this gateway's free-tier catalog (see
# engine/providers/all.py and tests/llm_gateway/golden/factories.py for the
# actual roster). These are NOT live prices -- just order-of-magnitude
# stand-ins for the "cost avoided" narrative. Anything not listed falls back
# to DEFAULT_RATE.
DEFAULT_RATE = 0.0003  # $/1k tokens -- conservative small-model blended rate
_MODEL_RATES_PER_1K_USD: dict[str, float] = {
    "gemini-3-pro": 0.006,
    "gemini-3-flash": 0.0009,
    "gemini-3.1-pro": 0.006,
    "gemini-3.1-flash-lite": 0.0003,
    "gemini-2.5-pro": 0.0035,
    "gemini-2.5-flash": 0.0009,
    "gemini-2.0-flash": 0.0003,
    "gpt-4o": 0.0075,
    "gpt-4o-mini": 0.0004,
    "llama-3.3-70b-versatile": 0.0007,
    "meta/llama-3.3-70b": 0.0007,
    "mistral-small-latest": 0.0006,
    "mistral-large-latest": 0.006,
    "command-r": 0.0008,
    "command-r-plus": 0.0065,
}


def estimate_tokens(prompt: str, completion: Any) -> int:
    """ceil(len/4) heuristic over prompt + completion text, summed.

    Mirrors ``service.openai_compat._estimated_tokens`` exactly (see that
    module's docstring: usage is "ESTIMATED, not metered"); duplicated rather
    than imported to avoid a handler.py <-> openai_compat.py import cycle
    (openai_compat already imports serve_generate from handler).
    ``completion`` is a str for a text generation or a JSON-serializable
    object (dict/list) for a schema-backed one, matching
    ``contract.ModelGeneration.result``.
    """
    completion_text = completion if isinstance(completion, str) else _safe_json(completion)
    return math.ceil(len(prompt) / 4) + math.ceil(len(completion_text) / 4)


def _safe_json(value: Any) -> str:
    try:
        return json.dumps(value)
    except TypeError:
        return str(value)


def cost_avoided_usd(model: str, tokens: int) -> float:
    rate = _MODEL_RATES_PER_1K_USD.get(model, DEFAULT_RATE)
    return (tokens / 1000.0) * rate


def render_latest() -> bytes:
    return generate_latest(REGISTRY)
