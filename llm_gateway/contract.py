"""Wire-level client contract of the LLM gateway.

Every symbol here is a compatibility promise. The sentinel strings are
matched with `in str(exc)` by 7 consumer modules; the exception hierarchy
drives Celery defer-vs-retry-vs-fail decisions. Do not rename, re-parent,
or reword anything in this module without a migration for every consumer.
"""

from __future__ import annotations

from dataclasses import dataclass

PROVIDER_EXHAUSTION_MESSAGE = "No AI models available across any configured provider"
INVENTORY_WARMING_MESSAGE = "AI provider inventory is warming; generation deferred"
NO_PROVIDER_KEYS_MESSAGE = "No AI provider API keys are configured"


class AllModelsExhaustedError(Exception):
    """Raised when all routable models have been tried and failed."""


class AIInventoryWarmingError(AllModelsExhaustedError):
    """Raised when provider inventory is still warming during cold-start."""


class AIConfigurationError(Exception):
    """Raised when the AI client cannot be configured."""


class GatewayUnavailableError(Exception):
    """The gateway itself could not be reached (network/5xx). NOT exhaustion:
    callers' generic `except Exception` retry paths are the intended handler."""


class GatewayTimeoutError(GatewayUnavailableError):
    """The gateway accepted the request but did not answer in time."""


@dataclass(frozen=True)
class ModelGeneration:
    """Structured result metadata for an AI generation."""

    result: object
    provider: str
    model: str
    attempt: int
    prompt_hash: str
    schema_name: str | None
    feature_name: str | None
    duration_ms: float
    routing_profile: str | None = None
    structured_output_mode: str | None = None
    fallback_rank: int | None = None
    credential_id: str | None = None
    credential_label: str | None = None

    @property
    def model_used(self) -> str:
        if self.credential_id:
            return f"{self.provider}[{self.credential_id}]:{self.model}"
        return f"{self.provider}:{self.model}"
