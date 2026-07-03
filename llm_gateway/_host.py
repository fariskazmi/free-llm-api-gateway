"""Host bindings — the ONLY module through which the engine touches its host.

In the standalone gateway the host IS this repo's own infra layer
(``llm_gateway.infra.*``): its logging, Redis client, DB session factories, ORM
models, and durable runtime-state helpers. The engine imports these bindings
only through this module, so swapping the infra implementation never touches any
other engine file. Keep this file free of logic.
"""

from __future__ import annotations

from llm_gateway.infra.db import get_worker_session_factory
from llm_gateway.infra.durable_runtime import (
    acknowledge_ai_alert,
    get_runtime_state,
    list_ai_alerts,
    load_ai_generation_metrics,
    persist_ai_alert,
    record_ai_generation_metric,
    set_runtime_state,
)
from llm_gateway.infra.logging import get_logger, redact_sensitive_string
from llm_gateway.infra.models import AiProviderState, LlmGatewayConsumer
from llm_gateway.infra.redis import redis_client

__all__ = [
    "AiProviderState",
    "LlmGatewayConsumer",
    "acknowledge_ai_alert",
    "get_logger",
    "get_runtime_state",
    "get_worker_session_factory",
    "list_ai_alerts",
    "load_ai_generation_metrics",
    "persist_ai_alert",
    "record_ai_generation_metric",
    "redact_sensitive_string",
    "redis_client",
    "set_runtime_state",
]
