"""AI Model Fallback Manager with scored catalog routing and dynamic registry."""

import asyncio
import hashlib
import json
import random
import time
import warnings
from collections import Counter
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import Any

import httpx
from google import genai
from google.genai import types as genai_types
from google.genai.errors import ClientError, ServerError

from llm_gateway.settings import gateway_settings as settings
from llm_gateway._host import (
    get_logger,
    get_runtime_state,
    list_ai_alerts,
    load_ai_generation_metrics,
    persist_ai_alert,
    redact_sensitive_string,
    set_runtime_state,
)
from llm_gateway.contract import (
    INVENTORY_WARMING_MESSAGE,
    NO_PROVIDER_KEYS_MESSAGE,
    PROVIDER_EXHAUSTION_MESSAGE,
    AIConfigurationError,
    AIInventoryWarmingError,
    AllModelsExhaustedError,
    ModelGeneration,
)
from llm_gateway.wire import WireSchemaShim
from llm_gateway.engine.generation_metrics import (
    AI_METRICS_EVENT_LIMIT,
    AI_METRICS_EVENTS_REDIS_KEY,
    AI_METRICS_REDIS_KEY,
    AI_METRICS_TTL_SECONDS,
    record_generation_metric,
)
from llm_gateway.engine.model_registry import (
    AvailabilityStatus,
    CertificationStatus,
    FreeStatus,
    ProviderModelRecord,
)
from llm_gateway.engine.provider_generation import (
    ollama_cloud_message_text,
    openrouter_choice_text,
)
from llm_gateway.engine.provider_credentials import (
    ProviderCredential,
    credential_public_payload,
    credentials_for_settings,
)
from llm_gateway.engine.provider_state import (
    AI_PROVIDER_STATE_REDIS_KEY,
    AI_PROVIDER_STATE_REFRESH_SECONDS,
    AI_PROVIDER_STATE_TTL_SECONDS,
    ProviderStateSnapshot,
    delete_provider_state_snapshot,
    load_provider_state_snapshots,
    persist_provider_state_snapshots,
    provider_state_cache_stale,
)
from llm_gateway.engine.response_parsing import (
    OutputValidationError,
    _clean_malformed_json,
    _extract_json_payload,
    _is_schema_fragment,
    parse_response_with_schema,
)

logger = get_logger(__name__)
MAX_AI_ERROR_LOG_CHARS = 1000

_LEGACY_REEXPORTS = (
    AI_METRICS_EVENT_LIMIT,
    AI_METRICS_TTL_SECONDS,
    AI_PROVIDER_STATE_REDIS_KEY,
    AI_PROVIDER_STATE_REFRESH_SECONDS,
    AI_PROVIDER_STATE_TTL_SECONDS,
    _clean_malformed_json,
    _extract_json_payload,
    _is_schema_fragment,
)


def _sanitize_ai_error(error: object) -> str:
    raw_error = str(error) or error.__class__.__name__
    sanitized = redact_sensitive_string(raw_error)
    if len(sanitized) <= MAX_AI_ERROR_LOG_CHARS:
        return sanitized
    return f"{sanitized[:MAX_AI_ERROR_LOG_CHARS]}...[truncated]"


def _parse_provider_concurrency_limits(raw: str, *, default_limit: int) -> dict[str, int]:
    limits: dict[str, int] = {}
    for chunk in raw.split(","):
        if "=" not in chunk:
            continue
        provider, value = (part.strip() for part in chunk.split("=", 1))
        if not provider:
            continue
        try:
            limit = int(value)
        except ValueError:
            continue
        if limit <= 0:
            continue
        limits[provider] = max(1, limit)
    return limits


# Short cooldown applied when a model returns structurally invalid output
# (schema echo / unparseable JSON). Long enough to briefly down-rank a
# consistently-broken model, short enough not to over-penalise a model that only
# occasionally emits malformed output.
OUTPUT_VALIDATION_BACKOFF_SECONDS = 30.0
# Number of consecutive output-validation failures before a model is briefly
# cooled down. Set above 1 so a single failure still lets the within-call
# structured-mode fallback (json_schema -> json_object -> json_prompt) proceed,
# while a model that is genuinely broken for a feature gets down-ranked.
OUTPUT_VALIDATION_FAILURE_COOLDOWN_THRESHOLD = 2

# Backoff time (seconds) when a model hits a rate limit
DEFAULT_BACKOFF_SECONDS = 60
RPM_BACKOFF_SECONDS = 75
DEFAULT_RATE_LIMIT_BACKOFF_SECONDS = 5 * 60
DAILY_QUOTA_BACKOFF_SECONDS = 24 * 60 * 60
MODEL_HEALTH_REDIS_KEY = "ai:model_health:v1"
MODEL_HEALTH_TTL_SECONDS = 24 * 60 * 60
AI_ALERT_REDIS_KEY = "ai:admin_alerts:v1"
AI_ALERT_TTL_SECONDS = 24 * 60 * 60
AI_ALERT_EVENT_LIMIT = 50
AI_PROVIDER_QUOTA_REDIS_KEY = "ai:provider_quota:v1"
AI_PROVIDER_QUOTA_TTL_SECONDS = 24 * 60 * 60

# Quota headers that carry rate-limit-ERA signals (retry-after, remaining/reset
# windows). They are snapshots of a single response: most providers only record
# them from error responses, and nothing else rewrites them, so a frozen copy
# must never steer routing forever (R16). They are stripped from both state
# lanes on the next success and aged out of scoring via the recorded_at stamp.
TRANSIENT_QUOTA_HEADER_KEYS = frozenset(
    {
        "retry-after",
        "x-ratelimit-remaining",
        "x-ratelimit-remaining-requests",
        "x-ratelimit-remaining-tokens",
        "x-ratelimit-reset",
        "x-ratelimit-reset-requests",
        "x-ratelimit-reset-tokens",
        "ratelimit-remaining",
        "ratelimit-reset",
    }
)
# Synthetic entry stamped into ProviderStateSnapshot.quota_headers when a quota
# snapshot is recorded (str(epoch); quota_headers round-trips as dict[str, str]).
QUOTA_HEADERS_RECORDED_AT_KEY = "recorded_at"
# Horizon after which transient quota headers stop influencing the headroom
# score (rate-limit windows are minutes-scale; retry-after uses its own
# duration instead).
QUOTA_HEADER_FRESHNESS_SECONDS = 15 * 60

# Default per-request timeout (seconds) for the native Gemini client, which does
# not honour the httpx-style ``timeout_seconds`` plumbing used by the HTTP
# providers. Matches the ``timeout_seconds or 90`` fallback those helpers apply.
DEFAULT_GEMINI_TIMEOUT_SECONDS = 90.0

# Upper bound on how many scored candidates a single ``generate_with_metadata``
# call will walk before raising ``AllModelsExhaustedError``. Without this cap a
# single enrichment under a broad provider outage can serially fan out across
# every model x credential x structured-mode x retry combination, starving the
# worker pool and amplifying load on already-failing providers. Mirrors the
# ``routing_preview`` slice. Falls back to this constant when the optional
# ``settings.AI_MAX_FALLBACK_CANDIDATES`` field is absent.
DEFAULT_MAX_FALLBACK_CANDIDATES = 12


def _active_quota_headers(headers: dict[str, str]) -> dict[str, str]:
    """Return quota headers with expired rate-limit-era signals removed.

    Headers are recorded once per response and frozen in durable state (Redis
    7d TTL + DB indefinitely); without aging, one 429 suppressed — or a frozen
    positive ``remaining`` inflated — the quota-headroom score forever (R16).
    Transient keys are kept only while fresh: ``retry-after`` for its own
    duration (it has duration semantics), the remaining/reset windows for
    ``QUOTA_HEADER_FRESHNESS_SECONDS``. Headers persisted before the
    ``recorded_at`` stamp existed have unknown age and are treated as stale.
    Non-transient keys (limits, gateway ids) pass through untouched.
    """
    if not headers:
        return {}
    raw_recorded_at = headers.get(QUOTA_HEADERS_RECORDED_AT_KEY)
    try:
        recorded_at = float(raw_recorded_at) if raw_recorded_at is not None else None
    except (TypeError, ValueError):
        recorded_at = None
    now = time.time()
    active: dict[str, str] = {}
    for key, value in headers.items():
        if key == QUOTA_HEADERS_RECORDED_AT_KEY:
            continue
        if key not in TRANSIENT_QUOTA_HEADER_KEYS:
            active[key] = value
            continue
        if recorded_at is None:
            continue
        if key == "retry-after":
            try:
                active_for = max(float(value), 1.0)
            except (TypeError, ValueError):
                active_for = float(QUOTA_HEADER_FRESHNESS_SECONDS)
            if now < recorded_at + active_for:
                active[key] = value
            continue
        if now - recorded_at <= QUOTA_HEADER_FRESHNESS_SECONDS:
            active[key] = value
    return active


def _normalized_alert_error(error: str | None) -> str:
    return " ".join(str(error or "").split())[:500]


def _alert_id_for_signature(
    *, alert_type: str, provider: str, model: str, error: str | None
) -> str:
    normalized_error = _normalized_alert_error(error)
    digest = hashlib.sha256(
        "\0".join((alert_type, provider, model, normalized_error)).encode("utf-8")
    ).hexdigest()[:16]
    return f"{alert_type}:{provider}:{model}:{digest}"


AI_METRIC_PROVIDERS = (
    "gemini",
    "openrouter",
    "nvidia",
    "cloudflare",
    "mistral",
    "cerebras",
    "opencodezen",
    "groq",
    "cohere",
    "github_models",
    "huggingface",
    "vercel_ai_gateway",
    "zai",
    "llm7",
    "kilocode",
    "ollama_cloud",
)
STRUCTURED_OUTPUT_MODEL_PREFIXES = (
    "gemini-3.1-pro",
    "gemini-3.1-flash-lite",
    "gemini-3-flash",
    "gemini-3-pro",
    "gemini-2.5",
    "gemini-2.0",
)

# Reuse-surface conformance boundary: `service.openai_compat._map_model` rejects
# any `model` that is not a literal key here with a deterministic 400 (v1's HTTP
# surface is strict). The OLD in-process engine was tolerant of ANY profile
# string via `ROUTING_PROFILE_DEFAULTS.get(routing_profile, {})` (silently fell
# back to `{}` -> `{"text"}` required / no preference), so a profile could be
# invented consumer-side with no gateway-side change. That tolerance is gone on
# the v1 HTTP path: every routing_profile a consumer passes MUST be added here.
# `tests/service/test_openai_compat.py::test_all_mgp_routing_profiles_accepted`
# pins the full set motorcyclegearpicker's workers use as a conformance guard.
ROUTING_PROFILE_DEFAULTS: dict[str, dict[str, set[str]]] = {
    "smart_search": {
        "required": {"json_prompt"},
        "preferred": {"json_schema", "json_object"},
    },
    "product_enrichment": {
        "required": {"json_prompt"},
        "preferred": {"json_object", "json_prompt"},
    },
    "data_extraction": {
        # Structured-extraction task (e.g. motorcyclegearpicker's
        # fit_signal_miner mining fit signals out of product text) -- same shape
        # as product_enrichment: both are structured-output extraction over JSON.
        "required": {"json_prompt"},
        "preferred": {"json_object", "json_prompt"},
    },
    "narrative_quality": {
        "required": {"text"},
        "preferred": {"large_context"},
    },
    "admin_summary": {
        "required": {"text"},
        "preferred": set(),
    },
    "provider_probe": {
        "required": {"text"},
        "preferred": set(),
    },
}

STRUCTURED_OUTPUT_MODES = ("json_schema", "json_object", "json_prompt")


def _supports_structured_output(model_name: str) -> bool:
    return model_name.startswith(STRUCTURED_OUTPUT_MODEL_PREFIXES)


def _rate_limit_backoff_seconds(error: str) -> int:
    lower_error = error.lower()
    if any(
        token in lower_error
        for token in (
            "perday",
            "per day",
            "requests per day",
            "rpd",
            "generaterequestsperday",
        )
    ):
        return DAILY_QUOTA_BACKOFF_SECONDS
    if any(
        token in lower_error
        for token in (
            "perminute",
            "per minute",
            "requests per minute",
            "rpm",
            "generaterequestsperminute",
        )
    ):
        return RPM_BACKOFF_SECONDS
    return DEFAULT_RATE_LIMIT_BACKOFF_SECONDS


@dataclass
class ModelHealth:
    """Tracks the health/availability of a single model."""

    name: str
    available_after: float = 0.0  # Unix timestamp when the model becomes available again
    total_requests: int = 0
    total_failures: int = 0
    last_error: str | None = None
    history: list[tuple[float, bool]] = field(default_factory=list)  # (timestamp, is_success)
    consecutive_non_ratelimit_failures: int = 0
    consecutive_output_validation_failures: int = 0

    @property
    def is_available(self) -> bool:
        # Note: we always leave it slightly available as a last resort fallback,
        # but the cooldown reduces its priority.
        return time.time() >= self.available_after

    def _prune_history(self) -> None:
        cutoff = time.time() - (24 * 60 * 60)
        self.history = [h for h in self.history if h[0] > cutoff][-1000:]

    @property
    def failure_rate(self) -> float:
        self._prune_history()
        if not self.history:
            return 0.0
        failures = sum(1 for _, is_success in self.history if not is_success)
        return failures / len(self.history)

    def mark_success(self) -> None:
        self.total_requests += 1
        self.consecutive_non_ratelimit_failures = 0
        self.consecutive_output_validation_failures = 0
        self.history.append((time.time(), True))
        self._prune_history()

    def mark_failure(
        self,
        error: str,
        backoff_seconds: float = DEFAULT_BACKOFF_SECONDS,
        is_rate_limit: bool = False,
    ) -> None:
        self.total_requests += 1
        self.total_failures += 1
        self.last_error = error
        self.available_after = time.time() + backoff_seconds
        self.history.append((time.time(), False))
        self._prune_history()
        if not is_rate_limit:
            self.consecutive_non_ratelimit_failures += 1
        else:
            # Rate limits are expected; don't count toward alert threshold
            self.consecutive_non_ratelimit_failures = 0

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "is_available": self.is_available,
            "cooldown_remaining": max(0, self.available_after - time.time()),
            "total_requests": self.total_requests,
            "total_failures": self.total_failures,
            "failure_rate": round(self.failure_rate, 3),
            "last_error": self.last_error,
        }


@dataclass(frozen=True)
class CandidateScore:
    provider: str
    model_id: str
    score: float
    score_reasons: list[str]
    record: ProviderModelRecord
    credential_id: str | None = None
    credential_label: str | None = None


class ModelPool:
    """Manages a pool of catalog-backed AI models with automatic fallback."""

    def __init__(self) -> None:
        self._client: genai.Client | None = None
        self._client_loop_id: int | None = None
        self._credential_clients: dict[tuple[int, str], genai.Client] = {}
        self._api_key = settings.GEMINI_API_KEY.strip()
        self._openrouter_api_key = settings.OPENROUTER_API_KEY.strip()
        self._nvidia_api_key = settings.NVIDIA_API_KEY.strip()
        self._cloudflare_api_key = settings.CLOUDFLARE_API_KEY.strip()
        self._cloudflare_account_id = settings.CLOUDFLARE_ACCOUNT_ID.strip()
        self._mistral_api_key = settings.MISTRAL_API_KEY.strip()
        self._cerebras_api_key = settings.CEREBRAS_API_KEY.strip()
        self._opencodezen_api_key = settings.OPENCODEZEN_API_KEY.strip()
        self._groq_api_key = settings.GROQ_API_KEY.strip()
        self._cohere_api_key = settings.COHERE_API_KEY.strip()
        self._github_models_token = settings.GITHUB_MODELS_TOKEN.strip()
        self._huggingface_token = settings.HUGGINGFACE_TOKEN.strip()
        self._vercel_ai_gateway_api_key = settings.vercel_ai_gateway_api_key
        self._zai_api_key = settings.ZAI_API_KEY.strip()
        self._llm7_api_key = settings.LLM7_API_KEY.strip()
        self._kilocode_api_key = settings.kilocode_api_key
        self._ollama_api_key = settings.OLLAMA_API_KEY.strip()
        self._enabled_providers = set(settings.ai_enabled_providers_list)
        self._alert_threshold = settings.AI_ALERT_FAILURE_THRESHOLD
        self._free_routing_enabled = settings.AI_FREE_ROUTING_ENABLED
        self._allowed_free_statuses = set(settings.ai_allowed_free_statuses_list)
        self._account_quota_providers = set(settings.ai_account_quota_providers_list) or {"gemini"}
        self._include_account_quota_providers = settings.AI_INCLUDE_ACCOUNT_QUOTA_PROVIDERS
        self._include_developer_tier_providers = settings.AI_INCLUDE_DEVELOPER_TIER_PROVIDERS
        self._require_verified_free = settings.AI_REQUIRE_VERIFIED_FREE
        self._failure_threshold = max(1, settings.AI_PROVIDER_FAILURE_THRESHOLD)
        self._circuit_breaker_seconds = (
            max(
                1,
                settings.AI_PROVIDER_CIRCUIT_BREAKER_MINUTES,
            )
            * 60
        )
        self._provider_probe_enabled = settings.AI_PROVIDER_PROBE_ENABLED
        self._provider_concurrency_default = max(1, settings.AI_PROVIDER_CONCURRENCY_DEFAULT)
        self._provider_concurrency_limits = _parse_provider_concurrency_limits(
            settings.AI_PROVIDER_CONCURRENCY_LIMITS,
            default_limit=self._provider_concurrency_default,
        )
        # Distributed admission control (P1). Constructed lazily on first
        # shared-mode use (see the _admission property). Shared is the default
        # since P1.12, but the suite pins local (conftest) and rollback sets
        # AI_ADMISSION_MODE=local, so this may legitimately stay None; every
        # shared-only call site still guards on the flag so local mode does zero
        # Redis I/O.
        self._admission_controller: Any | None = None
        # Process-local per-provider concurrency clamp for LOCAL admission mode
        # (rollback / single-node / test path). Replaces the retired per-process
        # asyncio semaphores with identical per-provider caps
        # (AI_PROVIDER_CONCURRENCY_LIMITS) and no rate window. Built lazily and is
        # NOT an AdmissionController, so local mode constructs zero Redis state
        # (see the _local_admission property).
        self._local_admission_controller: Any | None = None
        self._model_availability: dict[
            tuple[str, str] | tuple[str, str, str],
            AvailabilityStatus,
        ] = {}
        self._provider_availability: dict[str, AvailabilityStatus] = {}
        self._manual_disabled_providers: dict[str, str] = {}
        self._provider_state: dict[
            tuple[str, str | None] | tuple[str, str, str | None],
            ProviderStateSnapshot,
        ] = {}
        self._provider_state_loaded = False
        self._provider_state_loaded_at = 0.0

        # Model health is populated lazily from live/catalog-backed records.
        self._health: dict[str, dict[str, ModelHealth]] = {
            provider: {} for provider in AI_METRIC_PROVIDERS
        }

        # Dynamic model registry (will be populated by model_registry module)
        self._dynamic_records: dict[str, list[ProviderModelRecord]] = {}

        # Strong references to fire-and-forget persistence tasks so they are not
        # garbage-collected before completion (asyncio only keeps weak refs).
        self._background_persist_tasks: set[asyncio.Task[Any]] = set()

    def _schedule_background(self, coro: Any, *, label: str) -> None:
        """Run a best-effort persistence coroutine off the hot path.

        The provider-state / health / metric writes are observability side
        effects; awaiting them inline on every attempt adds Redis round-trips to
        the critical AI path while holding the provider concurrency semaphore. We
        fire-and-forget them instead, holding a strong reference and logging (not
        raising) any failure so a slow/unavailable Redis cannot stall fallback.
        """
        try:
            task = asyncio.ensure_future(coro)
        except RuntimeError:
            # No running loop (e.g. called from sync context in a test) — close
            # the coroutine to avoid an "un-awaited coroutine" warning.
            close = getattr(coro, "close", None)
            if callable(close):
                close()
            return
        self._background_persist_tasks.add(task)

        def _on_done(completed: asyncio.Task[Any]) -> None:
            self._background_persist_tasks.discard(completed)
            if completed.cancelled():
                return
            exc = completed.exception()
            if exc is not None:
                logger.debug(
                    "ai_background_persist_failed",
                    label=label,
                    error=_sanitize_ai_error(exc),
                )

        task.add_done_callback(_on_done)

    async def drain_background_persists(self) -> None:
        """Await any in-flight fire-and-forget persistence tasks.

        Best-effort flush used for graceful shutdown and deterministic tests.
        Failures are already logged by the per-task done callback, so they are
        swallowed here.
        """
        pending = [task for task in self._background_persist_tasks if not task.done()]
        if not pending:
            return
        await asyncio.gather(*pending, return_exceptions=True)

    def provider_health(self, provider: str) -> dict[str, ModelHealth]:
        """Return the mutable health map for a provider."""
        return self._health.setdefault(provider, {})

    def _legacy_provider_health(self, provider: str, accessor: str) -> dict[str, ModelHealth]:
        warnings.warn(
            f"ModelPool.{accessor} is deprecated; use provider_health({provider!r}) instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.provider_health(provider)

    def _set_legacy_provider_health(
        self,
        provider: str,
        accessor: str,
        value: dict[str, ModelHealth],
    ) -> None:
        warnings.warn(
            f"ModelPool.{accessor} is deprecated; assign provider_health({provider!r}) instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        self._health[provider] = value

    # --- Legacy accessors for backward compatibility ---
    @property
    def _models(self) -> dict[str, ModelHealth]:
        return self._legacy_provider_health("gemini", "_models")

    @_models.setter
    def _models(self, value: dict[str, ModelHealth]) -> None:
        self._set_legacy_provider_health("gemini", "_models", value)

    @property
    def _openrouter_models(self) -> dict[str, ModelHealth]:
        return self._legacy_provider_health("openrouter", "_openrouter_models")

    @_openrouter_models.setter
    def _openrouter_models(self, value: dict[str, ModelHealth]) -> None:
        self._set_legacy_provider_health("openrouter", "_openrouter_models", value)

    @property
    def _nvidia_models(self) -> dict[str, ModelHealth]:
        return self._legacy_provider_health("nvidia", "_nvidia_models")

    @_nvidia_models.setter
    def _nvidia_models(self, value: dict[str, ModelHealth]) -> None:
        self._set_legacy_provider_health("nvidia", "_nvidia_models", value)

    @property
    def _cloudflare_models(self) -> dict[str, ModelHealth]:
        return self._legacy_provider_health("cloudflare", "_cloudflare_models")

    @_cloudflare_models.setter
    def _cloudflare_models(self, value: dict[str, ModelHealth]) -> None:
        self._set_legacy_provider_health("cloudflare", "_cloudflare_models", value)

    @property
    def _mistral_models(self) -> dict[str, ModelHealth]:
        return self._legacy_provider_health("mistral", "_mistral_models")

    @_mistral_models.setter
    def _mistral_models(self, value: dict[str, ModelHealth]) -> None:
        self._set_legacy_provider_health("mistral", "_mistral_models", value)

    @property
    def _cerebras_models(self) -> dict[str, ModelHealth]:
        return self._legacy_provider_health("cerebras", "_cerebras_models")

    @_cerebras_models.setter
    def _cerebras_models(self, value: dict[str, ModelHealth]) -> None:
        self._set_legacy_provider_health("cerebras", "_cerebras_models", value)

    @property
    def _opencodezen_models(self) -> dict[str, ModelHealth]:
        return self._legacy_provider_health("opencodezen", "_opencodezen_models")

    @_opencodezen_models.setter
    def _opencodezen_models(self, value: dict[str, ModelHealth]) -> None:
        self._set_legacy_provider_health("opencodezen", "_opencodezen_models", value)

    @property
    def _groq_models(self) -> dict[str, ModelHealth]:
        return self._legacy_provider_health("groq", "_groq_models")

    @_groq_models.setter
    def _groq_models(self, value: dict[str, ModelHealth]) -> None:
        self._set_legacy_provider_health("groq", "_groq_models", value)

    @property
    def _cohere_models(self) -> dict[str, ModelHealth]:
        return self._legacy_provider_health("cohere", "_cohere_models")

    @_cohere_models.setter
    def _cohere_models(self, value: dict[str, ModelHealth]) -> None:
        self._set_legacy_provider_health("cohere", "_cohere_models", value)

    def _credential_settings_snapshot(self) -> SimpleNamespace:
        return SimpleNamespace(
            GEMINI_API_KEY=self._api_key,
            OPENROUTER_API_KEY=self._openrouter_api_key,
            NVIDIA_API_KEY=self._nvidia_api_key,
            CLOUDFLARE_ACCOUNT_ID=self._cloudflare_account_id,
            CLOUDFLARE_API_KEY=self._cloudflare_api_key,
            MISTRAL_API_KEY=self._mistral_api_key,
            CEREBRAS_API_KEY=self._cerebras_api_key,
            OPENCODEZEN_API_KEY=self._opencodezen_api_key,
            GROQ_API_KEY=self._groq_api_key,
            COHERE_API_KEY=self._cohere_api_key,
            GITHUB_MODELS_TOKEN=self._github_models_token,
            HUGGINGFACE_TOKEN=self._huggingface_token,
            VERCEL_AI_GATEWAY_API_KEY=self._vercel_ai_gateway_api_key,
            AI_GATEWAY_API_KEY="",
            ZAI_API_KEY=self._zai_api_key,
            LLM7_API_KEY=self._llm7_api_key,
            KILOCODE_API_KEY=self._kilocode_api_key,
            KILO_API_KEY="",
            OLLAMA_API_KEY=self._ollama_api_key,
        )

    def _credentials_for_provider(self, provider: str) -> list[ProviderCredential]:
        if self._enabled_providers and provider not in self._enabled_providers:
            return []
        return credentials_for_settings(self._credential_settings_snapshot(), provider)

    def _credential_by_id(
        self,
        provider: str,
        credential_id: str | None,
    ) -> ProviderCredential | None:
        credentials = self._credentials_for_provider(provider)
        if not credential_id:
            return credentials[0] if credentials else None
        for credential in credentials:
            if credential.credential_id == credential_id:
                return credential
        return None

    def _is_provider_configured(self, provider: str) -> bool:
        """Check if a provider has sufficient configuration to be used."""
        return bool(self._credentials_for_provider(provider))

    def set_dynamic_records(self, provider: str, records: list[ProviderModelRecord]) -> None:
        """Set dynamically-fetched model records for a provider."""
        self._dynamic_records[provider] = records
        if provider not in self._health:
            self._health[provider] = {}
        for record in records:
            model_name = record.routing_key
            if model_name not in self._health[provider]:
                self._health[provider][model_name] = ModelHealth(name=model_name)
            if record.availability_status != AvailabilityStatus.UNKNOWN:
                self._model_availability[(provider, model_name)] = record.availability_status

    def _get_records_for_provider(self, provider: str) -> list[ProviderModelRecord]:
        """Get the effective model records for a provider."""
        return list(self._dynamic_records.get(provider, []))

    @staticmethod
    def _state_key(
        provider: str,
        model_id: str | None = None,
        credential_id: str | None = None,
    ) -> tuple[str, str | None] | tuple[str, str, str | None]:
        if credential_id:
            return (provider, credential_id, model_id)
        return (provider, model_id)

    def _get_state(
        self,
        provider: str,
        model_id: str | None = None,
        credential_id: str | None = None,
    ) -> ProviderStateSnapshot | None:
        if credential_id:
            specific = self._provider_state.get(
                self._state_key(provider, model_id, credential_id)
            )
            if specific is not None:
                return specific
        return self._provider_state.get(self._state_key(provider, model_id))

    @staticmethod
    def _record_route_key(record: ProviderModelRecord) -> str:
        return record.routing_key

    @staticmethod
    def _tracking_model_name(model_name: str, credential_id: str | None = None) -> str:
        return f"{credential_id}:{model_name}" if credential_id else model_name

    @staticmethod
    def _availability_key(
        provider: str,
        model_name: str,
        credential_id: str | None = None,
    ) -> tuple[str, str] | tuple[str, str, str]:
        if credential_id:
            return (provider, credential_id, model_name)
        return (provider, model_name)

    def _model_availability_status(
        self,
        provider: str,
        model_name: str,
        credential_id: str | None = None,
    ) -> AvailabilityStatus | None:
        if credential_id:
            status = self._model_availability.get(
                self._availability_key(provider, model_name, credential_id)
            )
            if status is not None:
                return status
        return self._model_availability.get(self._availability_key(provider, model_name))

    def _record_state(
        self,
        record: ProviderModelRecord,
        credential_id: str | None = None,
    ) -> ProviderStateSnapshot | None:
        return self._get_state(
            record.provider,
            self._record_route_key(record),
            credential_id,
        ) or (
            self._get_state(record.provider, record.model_id, credential_id)
            if record.route_id and record.route_id != record.model_id
            else None
        )

    def _set_state(self, snapshot: ProviderStateSnapshot) -> ProviderStateSnapshot:
        self._provider_state[
            self._state_key(snapshot.provider, snapshot.model_id, snapshot.credential_id)
        ] = snapshot
        return snapshot

    def _provider_state_cache_stale(self) -> bool:
        return provider_state_cache_stale(
            loaded=self._provider_state_loaded,
            loaded_at=self._provider_state_loaded_at,
        )

    async def _load_provider_state(
        self,
        redis_client: Any | None = None,
        *,
        force: bool = False,
    ) -> None:
        """Load durable provider state from Redis into the process-local cache."""
        if not force and not self._provider_state_cache_stale():
            return
        if redis_client is None:
            try:
                from llm_gateway._host import redis_client as shared_redis_client

                redis_client = shared_redis_client
            except Exception:
                return

        snapshots = await load_provider_state_snapshots(redis_client, logger=logger)
        for snapshot in snapshots:
            self._set_state(snapshot)
            self._apply_state_to_local_caches(snapshot)
        self._provider_state_loaded = True
        self._provider_state_loaded_at = time.time()

    async def _persist_provider_state(
        self,
        redis_client: Any | None = None,
        snapshots: list[ProviderStateSnapshot] | None = None,
    ) -> None:
        """Persist provider/model state snapshots without blocking routing."""
        if redis_client is None:
            try:
                from llm_gateway._host import redis_client as shared_redis_client

                redis_client = shared_redis_client
            except Exception:
                return
        selected = snapshots or list(self._provider_state.values())
        if not selected:
            return
        await persist_provider_state_snapshots(redis_client, selected, logger=logger)

    async def persist_provider_state(self) -> None:
        """Public wrapper over ``_persist_provider_state`` for the admin route layer.

        The service admin routes must persist provider state after a manual
        disable / enable / circuit-breaker clear without reaching into the
        private method; this one-liner exposes exactly that fire-and-forget
        durable persist. The private method stays intact for internal callers.
        """
        await self._persist_provider_state()

    async def _delete_provider_state(
        self,
        *,
        provider: str,
        model_id: str | None = None,
        credential_id: str | None = None,
        redis_client: Any | None = None,
    ) -> None:
        self._provider_state.pop(self._state_key(provider, model_id, credential_id), None)
        if redis_client is None:
            try:
                from llm_gateway._host import redis_client as shared_redis_client

                redis_client = shared_redis_client
            except Exception:
                return
        await delete_provider_state_snapshot(
            redis_client,
            provider=provider,
            credential_id=credential_id,
            model_id=model_id,
            logger=logger,
        )

    def _apply_state_to_local_caches(self, snapshot: ProviderStateSnapshot) -> None:
        # RECONCILE (not just add): an admin re-enable / clear-circuit-breaker /
        # clear-capability-mismatch persists a snapshot with manual_disabled_reason
        # cleared and availability_status=UNKNOWN. Long-lived WORKER processes reload
        # that snapshot, so a cleared state must REMOVE the previously-cached block,
        # not be ignored — otherwise the model/provider stays blocked in every worker
        # that observed the disable until process restart (shrinking the routable
        # pool and accelerating AllModelsExhaustedError).
        if snapshot.model_id is None:
            if not snapshot.credential_id:
                if snapshot.manual_disabled_reason:
                    self._manual_disabled_providers[snapshot.provider] = (
                        snapshot.manual_disabled_reason
                    )
                else:
                    self._manual_disabled_providers.pop(snapshot.provider, None)
                if snapshot.availability_status != AvailabilityStatus.UNKNOWN:
                    self._provider_availability[snapshot.provider] = snapshot.availability_status
                else:
                    self._provider_availability.pop(snapshot.provider, None)
            return
        model_key = self._availability_key(
            snapshot.provider,
            snapshot.model_id,
            snapshot.credential_id,
        )
        if snapshot.availability_status != AvailabilityStatus.UNKNOWN:
            self._model_availability[model_key] = snapshot.availability_status
        else:
            self._model_availability.pop(model_key, None)
        if snapshot.cooldown_until:
            health = self._health.setdefault(snapshot.provider, {}).setdefault(
                self._tracking_model_name(snapshot.model_id, snapshot.credential_id),
                ModelHealth(name=snapshot.model_id),
            )
            health.available_after = max(health.available_after, snapshot.cooldown_until)
        elif snapshot.availability_status == AvailabilityStatus.UNKNOWN:
            # A genuinely cleared snapshot (admin clear-circuit-breaker: no cooldown
            # + UNKNOWN) must also reset the HEALTH cooldown in long-lived workers —
            # the R9 reconcile only popped _model_availability, leaving a tripped
            # circuit-breaker's health.available_after ~30 min in the future so
            # _is_record_routable kept excluding the model. Mirror clear_circuit_breaker.
            existing = self._health.get(snapshot.provider, {}).get(
                self._tracking_model_name(snapshot.model_id, snapshot.credential_id)
            )
            if existing is not None:
                existing.available_after = 0
                existing.consecutive_non_ratelimit_failures = 0

    @staticmethod
    def _state_blocks_required_capability(
        snapshot: ProviderStateSnapshot | None,
        required_capabilities: set[str],
    ) -> bool:
        if snapshot is None:
            return False
        if snapshot.availability_status != AvailabilityStatus.CAPABILITY_MISMATCH:
            return False
        if not snapshot.is_on_cooldown:
            return False
        if not snapshot.failure_kind:
            return True
        if snapshot.failure_kind.startswith("capability_mismatch:"):
            capability = snapshot.failure_kind.split(":", 1)[1]
            return capability in required_capabilities
        return True

    def _is_record_routable(
        self,
        record: ProviderModelRecord,
        *,
        required_capabilities: set[str] | None = None,
        credential_id: str | None = None,
    ) -> bool:
        if record.disabled_reason:
            return False
        if credential_id and self._credential_by_id(record.provider, credential_id) is None:
            return False
        if not self._is_provider_configured(record.provider):
            return False
        required = self._normalized_required_capabilities(
            required_capabilities=required_capabilities
        )
        provider_state = self._get_state(record.provider, credential_id=credential_id)
        route_key = self._record_route_key(record)
        model_state = self._record_state(record, credential_id)
        if provider_state and provider_state.manual_disabled_reason:
            return False
        if provider_state and provider_state.is_on_cooldown:
            return False
        if provider_state and provider_state.availability_status == AvailabilityStatus.AUTH_FAILED:
            return False
        if model_state and model_state.manual_disabled_reason:
            return False
        if model_state and model_state.is_on_cooldown:
            return False
        if model_state and model_state.availability_status in {
            AvailabilityStatus.AUTH_FAILED,
            AvailabilityStatus.MANUALLY_DISABLED,
        }:
            return False
        if self._state_blocks_required_capability(model_state, required):
            return False
        if record.provider in self._manual_disabled_providers:
            return False
        provider_status = self._provider_availability.get(record.provider)
        if provider_status in {
            AvailabilityStatus.AUTH_FAILED,
            AvailabilityStatus.MANUALLY_DISABLED,
        }:
            return False
        model_status = self._model_availability_status(
            record.provider,
            route_key,
            credential_id,
        )
        if model_status in {
            AvailabilityStatus.AUTH_FAILED,
            AvailabilityStatus.CAPABILITY_MISMATCH,
            AvailabilityStatus.MANUALLY_DISABLED,
        }:
            return False
        health = self._health.get(record.provider, {}).get(
            self._tracking_model_name(route_key, credential_id)
        )
        if health is not None and not health.is_available:
            return False
        if not self._record_supports_capabilities(record, required):
            return False
        if not self._free_routing_enabled:
            return True
        if not self._record_free_policy_allows(record):
            return False
        return self._record_is_certified_free(record, credential_id)

    def _is_record_routable_for_any_credential(
        self,
        record: ProviderModelRecord,
        *,
        required_capabilities: set[str] | None = None,
    ) -> bool:
        """Routable under ANY of the provider's credentials.

        Multi-key providers persist certification/health state per credential, so a
        credential-agnostic routability check (credential_id=None) reads the empty
        agnostic key and wrongly excludes certified models. Single-key providers
        resolve to one credential with credential_id=None -> identical to before."""
        credentials = self._credentials_for_provider(record.provider)
        if not credentials:
            return self._is_record_routable(
                record, required_capabilities=required_capabilities
            )
        return any(
            self._is_record_routable(
                record,
                required_capabilities=required_capabilities,
                credential_id=credential.credential_id,
            )
            for credential in credentials
        )

    def _best_effective_certification_status(
        self, record: ProviderModelRecord
    ) -> CertificationStatus:
        """The most-favorable certification status across the provider's credentials
        (CERTIFIED if any credential is certified), so multi-key certified models are
        not displayed/sorted as uncertified."""
        credentials = self._credentials_for_provider(record.provider)
        if not credentials:
            return self._effective_certification_status(record)
        statuses = [
            self._effective_certification_status(record, credential.credential_id)
            for credential in credentials
        ]
        if CertificationStatus.CERTIFIED in statuses:
            return CertificationStatus.CERTIFIED
        return statuses[0]

    def _record_free_policy_allows(self, record: ProviderModelRecord) -> bool:
        if not self._free_routing_enabled:
            return True
        if record.free_status == FreeStatus.ACCOUNT_QUOTA_FREE:
            return (
                self._include_account_quota_providers
                or record.provider in self._account_quota_providers
            )
        if record.free_status == FreeStatus.PLAN_ALLOWLIST_FREE:
            return self._include_developer_tier_providers
        return record.free_status.value in self._allowed_free_statuses

    def _record_is_certified_free(
        self,
        record: ProviderModelRecord,
        credential_id: str | None = None,
    ) -> bool:
        if not self._require_verified_free:
            return True
        if self._record_is_static_hint(record):
            return False
        if (
            self._effective_certification_status(record, credential_id)
            == CertificationStatus.CERTIFIED
        ):
            return True
        return False

    def _effective_certification_status(
        self,
        record: ProviderModelRecord,
        credential_id: str | None = None,
    ) -> CertificationStatus:
        state = self._record_state(record, credential_id)
        if not state:
            return record.certification_status
        if state.availability_status == AvailabilityStatus.AVAILABLE and bool(
            state.last_success_at
        ):
            return CertificationStatus.CERTIFIED
        if state.probe_status == "failed" or state.availability_status in {
            AvailabilityStatus.AUTH_FAILED,
            AvailabilityStatus.QUOTA_EXHAUSTED,
            AvailabilityStatus.PROVIDER_ERROR,
        }:
            return CertificationStatus.FAILED
        return record.certification_status

    def _effective_certified_at(
        self,
        record: ProviderModelRecord,
        credential_id: str | None = None,
    ) -> float | None:
        if (
            self._effective_certification_status(record, credential_id)
            != CertificationStatus.CERTIFIED
        ):
            return record.certified_at
        state = self._record_state(record, credential_id)
        return record.certified_at or (state.last_success_at if state else None) or (
            state.probe_at if state else None
        )

    def _effective_certification_error_kind(
        self,
        record: ProviderModelRecord,
        credential_id: str | None = None,
    ) -> str | None:
        if (
            self._effective_certification_status(record, credential_id)
            == CertificationStatus.CERTIFIED
        ):
            return None
        state = self._record_state(record, credential_id)
        return (
            record.certification_error_kind
            or (state.failure_kind if state else None)
            or (
                state.availability_status.value
                if state and state.availability_status != AvailabilityStatus.UNKNOWN
                else None
            )
        )

    @staticmethod
    def _record_is_static_hint(record: ProviderModelRecord) -> bool:
        return record.source.startswith("static_")

    @staticmethod
    def _normalized_required_capabilities(
        *,
        required_capabilities: set[str] | None = None,
    ) -> set[str]:
        return set(required_capabilities or set())

    @staticmethod
    def _record_supports_capabilities(
        record: ProviderModelRecord,
        required_capabilities: set[str],
    ) -> bool:
        for capability in required_capabilities:
            if capability == "json":
                if not (
                    {"json", "json_prompt", "json_object", "json_schema"} & record.capabilities
                    or record.native_response_formats
                ):
                    return False
                continue
            if capability == "json_prompt":
                if not (
                    {"json", "json_prompt", "json_object", "json_schema"} & record.capabilities
                    or record.native_response_formats
                ):
                    return False
                continue
            if capability == "json_object":
                if not (
                    {"json_object", "json_schema"} & record.capabilities
                    or {"json_object", "json_schema"} & record.native_response_formats
                ):
                    return False
                continue
            if capability == "json_schema":
                if not (
                    "json_schema" in record.capabilities
                    or "json_schema" in record.native_response_formats
                ):
                    return False
                continue
            if capability == "tool_calling":
                if not (record.supports_tools or "tool_calling" in record.capabilities):
                    return False
                continue
            if capability == "streaming":
                if not (record.supports_streaming or "streaming" in record.capabilities):
                    return False
                continue
            if capability == "vision_input":
                if (
                    "image" not in record.input_modalities
                    and "vision_input" not in record.capabilities
                ):
                    return False
                continue
            if capability not in record.capabilities:
                return False
        return True

    def _candidate_score(
        self,
        record: ProviderModelRecord,
        *,
        required_capabilities: set[str],
        preferred_capabilities: set[str] | None = None,
        credential: ProviderCredential | None = None,
    ) -> CandidateScore:
        route_key = self._record_route_key(record)
        credential_id = credential.credential_id if credential else None
        health = self._health.get(record.provider, {}).get(
            self._tracking_model_name(route_key, credential_id)
        )
        model_state = self._record_state(record, credential_id)
        provider_state = self._get_state(record.provider, credential_id=credential_id)
        preferred = preferred_capabilities or set()
        reasons: list[str] = []
        score = 0.0
        wants_json = bool(
            {"json", "json_prompt", "json_object", "json_schema"}
            & (required_capabilities | preferred)
        )
        if wants_json:
            if (
                "json_schema" in record.native_response_formats
                or "json_schema" in record.capabilities
            ):
                score += 200.0
                reasons.append("native json_schema +200")
            elif (
                "json_object" in record.native_response_formats
                or "json_object" in record.capabilities
            ):
                score += 130.0
                reasons.append("native json_object +130")
            elif "json_prompt" in record.capabilities or "json" in record.capabilities:
                score += 40.0
                reasons.append("prompt json +40")
        availability = (
            model_state.availability_status
            if model_state and model_state.availability_status != AvailabilityStatus.UNKNOWN
            else record.availability_status
        )
        if availability in {AvailabilityStatus.AVAILABLE, AvailabilityStatus.UNKNOWN}:
            score += 100.0
            reasons.append("available +100")
        quota_score = self._quota_headroom_score(record, model_state, provider_state)
        if quota_score:
            score += quota_score
            reasons.append(f"quota headroom +{int(quota_score)}")
        success_ewma = (
            model_state.success_ewma
            if model_state and model_state.success_ewma is not None
            else (1.0 - health.failure_rate if health and health.total_requests else 0.5)
        )
        success_score = max(0.0, min(30.0, success_ewma * 30.0))
        if success_score:
            score += success_score
            reasons.append(f"success ewma +{round(success_score, 1)}")
        latency_ms = model_state.latency_ewma_ms if model_state else None
        if latency_ms is None:
            latency_score = 10.0
        elif latency_ms <= 1000:
            latency_score = 20.0
        elif latency_ms >= 5000:
            latency_score = 0.0
        else:
            latency_score = 20.0 * (1.0 - ((latency_ms - 1000.0) / 4000.0))
        if latency_score:
            score += latency_score
            reasons.append(f"latency ewma +{round(latency_score, 1)}")
        if record.free_status == FreeStatus.EXPLICIT_FREE:
            score += 10.0
            reasons.append("explicit free +10")
        elif record.free_status in {
            FreeStatus.ACCOUNT_QUOTA_FREE,
            FreeStatus.PLAN_ALLOWLIST_FREE,
        }:
            score += 6.0
            reasons.append(f"{record.free_status.value} +6")
        if record.quality_score is not None:
            quality_score = max(0.0, min(100.0, float(record.quality_score)))
            score += quality_score
            source = record.quality_source or "quality"
            reasons.append(f"quality {source} +{round(quality_score, 1)}")
        if health is not None:
            score -= health.failure_rate * 90.0
            if health.failure_rate:
                reasons.append(f"health failures -{round(health.failure_rate * 90.0, 1)}")
        if wants_json and model_state and model_state.schema_mode_success_ewma:
            schema_scores = [
                float(model_state.schema_mode_success_ewma[mode])
                for mode in STRUCTURED_OUTPUT_MODES
                if mode in model_state.schema_mode_success_ewma
            ]
            if schema_scores:
                schema_success = max(0.0, min(1.0, max(schema_scores)))
                schema_penalty = (1.0 - schema_success) * 120.0
                if schema_penalty:
                    score -= schema_penalty
                    reasons.append(f"schema mode failures -{round(schema_penalty, 1)}")
        if availability in {
            AvailabilityStatus.RATE_LIMITED,
            AvailabilityStatus.QUOTA_EXHAUSTED,
            AvailabilityStatus.PROVIDER_ERROR,
        }:
            score -= 80.0
            reasons.append(f"{availability.value} -80")
        jitter = random.uniform(0.0, 5.0)
        score += jitter
        if jitter:
            reasons.append(f"jitter +{round(jitter, 2)}")
        return CandidateScore(
            provider=record.provider,
            model_id=record.model_id,
            score=round(score, 3),
            score_reasons=reasons,
            record=record,
            credential_id=credential_id,
            credential_label=credential.credential_label if credential else None,
        )

    @staticmethod
    def _quota_headroom_score(
        record: ProviderModelRecord,
        model_state: ProviderStateSnapshot | None,
        provider_state: ProviderStateSnapshot | None,
    ) -> float:
        # Each lane's headers are aged independently BEFORE merging so a stale
        # provider-lane retry-after cannot poison the merged view (R16): only
        # signals still within their freshness window influence the score;
        # stale/legacy headers fall through to the key-metadata fallback.
        headers = {}
        if provider_state:
            headers.update(_active_quota_headers(provider_state.quota_headers))
        if model_state:
            headers.update(_active_quota_headers(model_state.quota_headers))
        # An ACTIVE retry-after means rate-limited regardless of any positive
        # remaining-* header captured by the same response — check it first so
        # a positive remaining cannot mask it (R16 loop-order quirk).
        raw_retry_after = headers.get("retry-after")
        if raw_retry_after is not None:
            try:
                float(raw_retry_after)
                return 0.0
            except (TypeError, ValueError):
                pass
        for key in (
            "x-ratelimit-remaining",
            "x-ratelimit-remaining-requests",
            "x-ratelimit-remaining-tokens",
            "ratelimit-remaining",
        ):
            raw = headers.get(key)
            if raw is None:
                continue
            try:
                remaining = float(raw)
            except (TypeError, ValueError):
                continue
            return 40.0 if remaining > 0 else 0.0
        key_metadata = record.provider_metadata.get("key")
        if isinstance(key_metadata, dict):
            for key in ("limit_remaining", "credits_remaining", "remaining"):
                try:
                    if float(key_metadata.get(key) or 0) > 0:
                        return 40.0
                except (TypeError, ValueError):
                    continue
        return 0.0

    def _build_candidate_scores(
        self,
        *,
        required_capabilities: set[str] | None = None,
        preferred_capabilities: set[str] | None = None,
    ) -> list[CandidateScore]:
        required = self._normalized_required_capabilities(
            required_capabilities=required_capabilities
        )
        preferred = set(preferred_capabilities or set())
        scored_candidates: list[tuple[float, int, int, str, CandidateScore]] = []

        for provider_index, provider in enumerate(AI_METRIC_PROVIDERS):
            if not self._is_provider_configured(provider):
                continue
            for credential_index, credential in enumerate(self._credentials_for_provider(provider)):
                records = [
                    record
                    for record in self._get_records_for_provider(provider)
                    if self._is_record_routable(
                        record,
                        required_capabilities=required,
                        credential_id=credential.credential_id,
                    )
                ]
                for record in records:
                    scored = self._candidate_score(
                        record,
                        required_capabilities=required,
                        preferred_capabilities=preferred,
                        credential=credential,
                    )
                    scored_candidates.append(
                        (
                            scored.score,
                            provider_index,
                            credential_index,
                            record.routing_key,
                            scored,
                        )
                    )

        scored_candidates.sort(key=lambda item: (-item[0], item[1], item[2], item[3]))
        return [
            candidate
            for (
                _score,
                _provider_index,
                _credential_index,
                _model_id,
                candidate,
            ) in scored_candidates
        ]

    def _build_candidate_list(
        self,
        *,
        required_capabilities: set[str] | None = None,
        preferred_capabilities: set[str] | None = None,
    ) -> list[tuple[str, str]]:
        """Build one global scored list of (provider, model) candidates."""
        return [
            (candidate.provider, candidate.record.routing_key)
            for candidate in self._build_candidate_scores(
                required_capabilities=required_capabilities,
                preferred_capabilities=preferred_capabilities,
            )
        ]

    @property
    def _admission(self) -> Any:
        """The distributed AdmissionController, built lazily on first shared-mode
        use and bound to the host Redis. Local mode never reads this property
        (the AI_ADMISSION_MODE=="shared" flag gates every call site), so the
        import + connection cost is paid only when running in shared mode."""
        if self._admission_controller is None:
            from llm_gateway._host import redis_client
            from llm_gateway.admission.controller import AdmissionController

            self._admission_controller = AdmissionController(settings, redis_client)
        return self._admission_controller

    @property
    def _local_admission(self) -> Any:
        """The process-local concurrency clamp used as the LOCAL-mode dispatch
        guard (the retired per-process semaphore's replacement). A
        ``LocalFallbackController`` parameterized with the real per-provider
        concurrency caps and NO rate window — same per-provider caps as the old
        semaphore, purely in-process, so local mode constructs zero Redis state.
        Built lazily and cached; distinct from the AdmissionController's own
        fail-closed clamp (that one is the Redis-down path inside shared mode)."""
        if self._local_admission_controller is None:
            from llm_gateway.admission.controller import LocalFallbackController

            self._local_admission_controller = LocalFallbackController(
                concurrency_limits=self._provider_concurrency_limits,
                concurrency_default=self._provider_concurrency_default,
                window_limit=None,
            )
        return self._local_admission_controller

    @staticmethod
    def _admission_lane(provider: str, credential_id: str | None) -> str:
        """Binding lane name shared with AdmissionController: the provider alone
        for a single-key lane, else ``provider:credential_id``."""
        return provider if credential_id is None else f"{provider}:{credential_id}"

    @asynccontextmanager
    async def _admission_slot(self, admission: Any):
        """Hold a dispatch for the lifetime of its concurrency permit, releasing
        it on exit. Shared mode releases the distributed lease via the
        AdmissionController; local mode releases the process-local
        LocalFallbackController semaphore. Both ``admit()`` calls return an
        ``Admission`` carrying the permit/lease this frees."""
        try:
            yield
        finally:
            if settings.AI_ADMISSION_MODE == "shared":
                await self._admission.release(admission)
            else:
                self._local_admission.release(admission.lease)

    async def _admission_report_failure(
        self,
        provider: str,
        model_name: str,
        availability: AvailabilityStatus,
        backoff_seconds: float,
        credential_id: str | None,
    ) -> None:
        """Awaited failure write-through (no-op in local mode). The breaker
        ``kind`` is the classified ``AvailabilityStatus.value`` — ``rate_limited``
        / ``quota_exhausted`` set a cooldown only; anything else also counts
        toward the rolling trip — and the already-computed backoff doubles as the
        cooldown so a 429 is visible to every replica before any redispatch."""
        if settings.AI_ADMISSION_MODE != "shared":
            return
        await self._admission.report_failure(
            provider, credential_id, model_name, availability.value, backoff_seconds
        )

    async def _admission_report_success(
        self, provider: str, credential_id: str | None
    ) -> None:
        """Awaited success write-through (no-op in local mode): one DEL that
        re-arms the lane's rolling failure log."""
        if settings.AI_ADMISSION_MODE != "shared":
            return
        await self._admission.report_success(provider, credential_id)

    async def routing_preview(
        self,
        *,
        routing_profile: str = "admin_summary",
        required_capabilities: set[str] | None = None,
        preferred_capabilities: set[str] | None = None,
        limit: int = 10,
    ) -> dict[str, Any]:
        try:
            await self._ensure_registry_loaded(force_cache_reload=True)
            await self._load_provider_state()
        except Exception as exc:
            logger.debug("routing_preview_state_load_failed", error=str(exc))
        profile_defaults = ROUTING_PROFILE_DEFAULTS.get(routing_profile, {})
        required = set(required_capabilities or profile_defaults.get("required") or {"text"})
        preferred = set(preferred_capabilities or profile_defaults.get("preferred") or set())
        candidates = self._build_candidate_scores(
            required_capabilities=required,
            preferred_capabilities=preferred,
        )
        return {
            "routing_profile": routing_profile,
            "required_capabilities": sorted(required),
            "preferred_capabilities": sorted(preferred),
            "candidates": [
                {
                    "provider": candidate.provider,
                    "credential_id": candidate.credential_id,
                    "credential_label": candidate.credential_label,
                    "model_id": candidate.model_id,
                    "route_id": candidate.record.route_id,
                    "route_label": candidate.record.route_label,
                    "score": candidate.score,
                    "score_reasons": candidate.score_reasons,
                    "availability_status": self._availability_for_record(
                        candidate.record,
                        candidate.credential_id,
                    ).value,
                    "free_status": candidate.record.free_status.value,
                    "quality_score": candidate.record.quality_score,
                    "quality_source": candidate.record.quality_source,
                    "certification_status": self._effective_certification_status(
                        candidate.record,
                        candidate.credential_id,
                    ).value,
                    "certified_at": self._effective_certified_at(
                        candidate.record,
                        candidate.credential_id,
                    ),
                    "certification_error_kind": self._effective_certification_error_kind(
                        candidate.record,
                        candidate.credential_id,
                    ),
                }
                for candidate in candidates[: max(1, min(limit, 50))]
            ],
        }

    def _availability_for_record(
        self,
        record: ProviderModelRecord,
        credential_id: str | None = None,
    ) -> AvailabilityStatus:
        route_key = self._record_route_key(record)
        state = self._record_state(record, credential_id)
        if state and state.availability_status != AvailabilityStatus.UNKNOWN:
            return state.availability_status
        return self._model_availability_status(
            record.provider,
            route_key,
            credential_id,
        ) or self._model_availability.get(
            (record.provider, route_key),
            record.availability_status,
        )

    @staticmethod
    def _quota_field(provider: str, credential_id: str | None = None) -> str:
        return f"{provider}:{credential_id}" if credential_id else provider

    def _quota_snapshot_for_credential(
        self,
        quota_by_provider: dict[str, Any],
        provider: str,
        credential_id: str | None = None,
    ) -> Any:
        return quota_by_provider.get(self._quota_field(provider, credential_id)) or (
            quota_by_provider.get(provider) if credential_id is None else None
        )

    def _credential_inventory_payload(
        self,
        credential: ProviderCredential,
        quota_by_provider: dict[str, Any],
    ) -> dict[str, Any]:
        provider_state = self._get_state(
            credential.provider,
            credential_id=credential.credential_id,
        )
        availability = (
            provider_state.availability_status
            if provider_state
            else self._provider_availability.get(
                credential.provider,
                AvailabilityStatus.UNKNOWN,
            )
            if credential.credential_id is None
            else AvailabilityStatus.UNKNOWN
        )
        return {
            **credential_public_payload(credential),
            "availability_status": availability.value,
            "disabled_reason": (
                provider_state.manual_disabled_reason
                if provider_state
                else self._manual_disabled_providers.get(credential.provider)
                if credential.credential_id is None
                else None
            ),
            "state_source": "redis" if provider_state else "process",
            "failure_kind": provider_state.failure_kind if provider_state else None,
            "failure_count": provider_state.failure_count if provider_state else 0,
            "cooldown_until": provider_state.cooldown_until if provider_state else None,
            "last_success_at": provider_state.last_success_at if provider_state else None,
            "last_failure_at": provider_state.last_failure_at if provider_state else None,
            "latency_ewma_ms": provider_state.latency_ewma_ms if provider_state else None,
            "success_ewma": provider_state.success_ewma if provider_state else None,
            "probe_status": provider_state.probe_status if provider_state else None,
            "probe_at": provider_state.probe_at if provider_state else None,
            "quota": self._quota_snapshot_for_credential(
                quota_by_provider,
                credential.provider,
                credential.credential_id,
            ),
        }

    def _record_credential_inventory_payload(
        self,
        record: ProviderModelRecord,
        credential: ProviderCredential,
    ) -> dict[str, Any]:
        credential_id = credential.credential_id
        record_state = self._record_state(record, credential_id)
        health = self._health.get(record.provider, {}).get(
            self._tracking_model_name(record.routing_key, credential_id)
        )
        return {
            **credential_public_payload(credential),
            "availability_status": self._availability_for_record(
                record,
                credential_id,
            ).value,
            "state_source": "redis" if record_state else "process",
            "failure_kind": (
                record_state.failure_kind if record_state else record.last_failure_kind
            ),
            "failure_count": record_state.failure_count if record_state else 0,
            "cooldown_until": record_state.cooldown_until if record_state else None,
            "last_success_at": (
                record_state.last_success_at if record_state else record.last_success_at
            ),
            "last_failure_at": (
                record_state.last_failure_at if record_state else record.last_failure_at
            ),
            "latency_ewma_ms": record_state.latency_ewma_ms if record_state else None,
            "success_ewma": record_state.success_ewma if record_state else None,
            "probe_status": record_state.probe_status if record_state else None,
            "probe_at": record_state.probe_at if record_state else None,
            "schema_mode_success_ewma": (
                record_state.schema_mode_success_ewma if record_state else {}
            ),
            "circuit_breaker_expires_at": health.available_after if health else None,
            "routable": self._is_record_routable(
                record,
                required_capabilities={"text"},
                credential_id=credential_id,
            ),
        }

    async def _ensure_registry_loaded(self, *, force_cache_reload: bool = False) -> None:
        """Load dynamic model registry from cache if enabled and not yet loaded."""
        if force_cache_reload or self._provider_state_cache_stale():
            await self._load_provider_state(force=force_cache_reload)
        if not settings.AI_MODEL_REGISTRY_ENABLED:
            return

        from llm_gateway.engine.model_registry import model_registry

        existing_records = model_registry.get_records()
        should_load_cache = force_cache_reload or (
            model_registry.is_stale and not existing_records
        )

        # If registry has cached data, apply it to the pool
        if should_load_cache:
            # Try loading from Redis first (non-blocking)
            try:
                loaded = await model_registry.load_from_redis()
                if not loaded and not existing_records:
                    return
            except Exception as exc:
                logger.debug("registry_load_failed", error=str(exc))
                if not existing_records:
                    return

        # Apply registry models to the pool
        for provider in AI_METRIC_PROVIDERS:
            records = model_registry.get_records(provider)
            if records:
                self.set_dynamic_records(provider, records)

    async def _provider_inventory_is_warming(self) -> bool:
        """Return whether no-candidate routing should defer for bootstrap warming."""
        try:
            from llm_gateway.engine import inventory_readiness

            status = await inventory_readiness.get_ai_inventory_bootstrap_status()
            return inventory_readiness.is_ai_inventory_warming(status)
        except Exception as exc:
            logger.debug("ai_inventory_warming_status_failed", error=str(exc))
            return False

    def _get_client(self) -> genai.Client:
        """Create the GenAI client lazily so API startup works without a key."""
        if not self._api_key:
            raise AIConfigurationError("GEMINI_API_KEY is not configured")

        try:
            loop_id = id(asyncio.get_running_loop())
        except RuntimeError:
            loop_id = None

        if self._client is None or self._client_loop_id != loop_id:
            self._client = genai.Client(
                api_key=self._api_key,
                vertexai=False,
                http_options=genai_types.HttpOptions(api_version="v1beta"),
            )
            self._client_loop_id = loop_id
        return self._client

    def _get_credential_client(self, credential: ProviderCredential | None) -> genai.Client:
        if credential is None or not credential.credential_id:
            return self._get_client()
        loop_id = id(asyncio.get_running_loop())
        key = (loop_id, credential.credential_id)
        client = self._credential_clients.get(key)
        if client is None:
            client = genai.Client(
                api_key=credential.api_key,
                http_options=genai_types.HttpOptions(api_version="v1beta"),
            )
            self._credential_clients[key] = client
        return client

    def get_health(self) -> list[dict]:
        """Return health status of all models (for admin dashboard)."""
        result = []
        for provider in AI_METRIC_PROVIDERS:
            configured = self._is_provider_configured(provider)
            disabled_reason = (
                "disabled_by_config"
                if self._enabled_providers and provider not in self._enabled_providers
                else None
            )
            records = self._get_records_for_provider(provider)
            provider_health = self._health.get(provider, {})
            for record in records:
                name = record.model_id
                # Health + availability are written under record.routing_key
                # (route_id or model_id; for OpenRouter provider-pinned routes
                # route_id = "{model_id}@{slug}" != model_id) — see
                # set_dynamic_records / _mark_model_*. Reading by model_id alone
                # missed those rows and reported a default healthy/idle row even
                # after repeated failures. Resolve with the write-path key, then
                # fall back to model_id for records where they coincide.
                tracking_key = self._tracking_model_name(record.routing_key)
                health = provider_health.get(tracking_key) or provider_health.get(name)
                availability_status = self._model_availability.get(
                    (provider, record.routing_key),
                    self._model_availability.get((provider, name), record.availability_status),
                ).value
                shared = {
                    "provider": provider,
                    "configured": configured,
                    "availability_status": availability_status,
                    "last_failure_kind": record.last_failure_kind,
                    "free_status": record.free_status.value,
                    "free_reason": record.free_reason,
                    "source": record.source,
                    "rate_limit_tier": record.rate_limit_tier,
                    "disabled_reason": disabled_reason or record.disabled_reason,
                }
                if health:
                    result.append({**health.to_dict(), **shared})
                else:
                    result.append(
                        {
                            "name": name,
                            "is_available": True,
                            "cooldown_remaining": 0,
                            "total_requests": 0,
                            "total_failures": 0,
                            "failure_rate": 0.0,
                            "last_error": None,
                            **shared,
                        }
                    )
        return result

    def _shared_health_from_payload(
        self,
        payload: dict[str, Any],
        local_health: list[dict],
    ) -> list[dict]:
        try:
            updated_at = float(payload.get("updated_at") or 0)
            models = payload.get("models")
            if not isinstance(models, list):
                return local_health
        except (TypeError, ValueError):
            logger.warning("ai_model_health_read_invalid")
            return local_health

        age_seconds = max(0, time.time() - updated_at) if updated_at else None
        shared_health = [
            {
                **item,
                "health_source": payload.get("source") or "worker",
                "updated_at": updated_at or None,
                "age_seconds": round(age_seconds, 1) if age_seconds is not None else None,
            }
            for item in models
            if isinstance(item, dict)
        ]
        return shared_health or local_health

    async def get_shared_health(self, redis_client: Any | None = None) -> list[dict]:
        """Return worker-persisted health when available, otherwise local health."""
        local_health = [
            {**item, "health_source": "process", "updated_at": None, "age_seconds": None}
            for item in self.get_health()
        ]
        durable_payload = await get_runtime_state(MODEL_HEALTH_REDIS_KEY)
        if durable_payload:
            if redis_client is not None:
                try:
                    await redis_client.set(
                        MODEL_HEALTH_REDIS_KEY,
                        json.dumps(durable_payload),
                        ex=MODEL_HEALTH_TTL_SECONDS,
                    )
                except Exception as exc:
                    logger.debug("ai_model_health_warm_failed", error=str(exc))
            return self._shared_health_from_payload(durable_payload, local_health)

        if redis_client is None:
            return local_health

        try:
            raw = await redis_client.get(MODEL_HEALTH_REDIS_KEY)
        except Exception as exc:
            logger.warning("ai_model_health_read_failed", error=str(exc))
            return local_health

        if not raw:
            return local_health

        try:
            payload = json.loads(raw)
        except (TypeError, ValueError, json.JSONDecodeError):
            logger.warning("ai_model_health_read_invalid")
            return local_health

        return self._shared_health_from_payload(payload, local_health)

    def _local_runtime_metrics(self) -> dict[str, Any]:
        """Summarize in-process counters when Redis metrics are unavailable."""
        health_by_provider = self.get_health()
        provider_metrics = []
        for provider in AI_METRIC_PROVIDERS:
            models = [item for item in health_by_provider if item["provider"] == provider]
            requests = sum(int(item.get("total_requests") or 0) for item in models)
            failures = sum(int(item.get("total_failures") or 0) for item in models)
            successes = max(0, requests - failures)
            provider_metrics.append(
                {
                    "provider": provider,
                    "configured": self._is_provider_configured(provider),
                    "requests": requests,
                    "successes": successes,
                    "failures": failures,
                    "success_rate": round(successes / requests, 3) if requests else None,
                    "average_duration_ms": None,
                    "last_attempt_at": None,
                    "last_success_at": None,
                    "last_failure_at": None,
                }
            )

        total_requests = sum(item["requests"] for item in provider_metrics)
        total_failures = sum(item["failures"] for item in provider_metrics)
        total_successes = max(0, total_requests - total_failures)
        return {
            "source": "process",
            "total_requests": total_requests,
            "total_successes": total_successes,
            "total_failures": total_failures,
            "success_rate": round(total_successes / total_requests, 3) if total_requests else None,
            "average_duration_ms": None,
            "last_attempt_at": None,
            "last_success_at": None,
            "last_failure_at": None,
            "providers": provider_metrics,
            "recent_events": [],
        }

    async def get_runtime_metrics(self, redis_client: Any | None = None) -> dict[str, Any]:
        """Return aggregate AI generation metrics for operational dashboards."""
        local_metrics = self._local_runtime_metrics()
        configured_by_provider = {
            provider: self._is_provider_configured(provider) for provider in AI_METRIC_PROVIDERS
        }
        durable_metrics = await load_ai_generation_metrics(
            configured_by_provider=configured_by_provider,
            providers=AI_METRIC_PROVIDERS,
        )
        if durable_metrics:
            return durable_metrics
        if redis_client is None:
            return local_metrics

        try:
            raw_metrics = await redis_client.hgetall(AI_METRICS_REDIS_KEY)
            raw_events = await redis_client.lrange(AI_METRICS_EVENTS_REDIS_KEY, 0, 9)
        except Exception as exc:
            logger.warning("ai_generation_metrics_read_failed", error=str(exc))
            return local_metrics

        if not raw_metrics:
            return local_metrics

        def value_for(field: str) -> Any:
            return raw_metrics.get(field) or raw_metrics.get(field.encode("utf-8"))

        def read_int(field: str) -> int:
            try:
                return int(float(value_for(field) or 0))
            except (TypeError, ValueError):
                return 0

        def read_float(field: str) -> float | None:
            try:
                value = value_for(field)
                return float(value) if value is not None else None
            except (TypeError, ValueError):
                return None

        def average_duration(prefix: str) -> float | None:
            requests = read_int(f"{prefix}requests")
            duration = read_float(f"{prefix}duration_ms")
            return round(duration / requests, 2) if requests and duration is not None else None

        provider_metrics = []
        for provider in AI_METRIC_PROVIDERS:
            prefix = f"provider:{provider}:"
            requests = read_int(f"{prefix}requests")
            successes = read_int(f"{prefix}successes")
            failures = read_int(f"{prefix}failures")
            provider_metrics.append(
                {
                    "provider": provider,
                    "configured": configured_by_provider.get(provider, False),
                    "requests": requests,
                    "successes": successes,
                    "failures": failures,
                    "success_rate": round(successes / requests, 3) if requests else None,
                    "average_duration_ms": average_duration(prefix),
                    "last_attempt_at": read_float(f"{prefix}last_attempt_at"),
                    "last_success_at": read_float(f"{prefix}last_success_at"),
                    "last_failure_at": read_float(f"{prefix}last_failure_at"),
                }
            )

        recent_events = []
        for raw_event in raw_events or []:
            try:
                if isinstance(raw_event, bytes):
                    raw_event = raw_event.decode("utf-8")
                event = json.loads(raw_event)
                if isinstance(event, dict):
                    recent_events.append(event)
            except (TypeError, ValueError, json.JSONDecodeError):
                continue

        total_requests = read_int("total_requests")
        total_successes = read_int("total_successes")
        total_failures = read_int("total_failures")
        return {
            "source": "redis",
            "total_requests": total_requests,
            "total_successes": total_successes,
            "total_failures": total_failures,
            "success_rate": round(total_successes / total_requests, 3) if total_requests else None,
            "average_duration_ms": average_duration("total_"),
            "last_attempt_at": read_float("last_attempt_at"),
            "last_success_at": read_float("last_success_at"),
            "last_failure_at": read_float("last_failure_at"),
            "providers": provider_metrics,
            "recent_events": recent_events,
        }

    async def get_ai_alerts(self, redis_client: Any | None = None) -> list[dict]:
        """Return active AI failure alerts from Redis."""
        durable_alerts = await list_ai_alerts(limit=AI_ALERT_EVENT_LIMIT)
        if durable_alerts:
            if redis_client is not None:
                try:
                    pipeline = redis_client.pipeline(transaction=False)
                    pipeline.delete(AI_ALERT_REDIS_KEY)
                    for alert in reversed(durable_alerts):
                        pipeline.lpush(AI_ALERT_REDIS_KEY, json.dumps(alert))
                    pipeline.ltrim(AI_ALERT_REDIS_KEY, 0, AI_ALERT_EVENT_LIMIT - 1)
                    pipeline.expire(AI_ALERT_REDIS_KEY, AI_ALERT_TTL_SECONDS)
                    await pipeline.execute()
                except Exception as exc:
                    logger.debug("ai_alerts_warm_failed", error=str(exc))
            return durable_alerts
        if redis_client is None:
            return []
        try:
            raw_alerts = await redis_client.lrange(AI_ALERT_REDIS_KEY, 0, AI_ALERT_EVENT_LIMIT - 1)
            alerts = []
            for raw in raw_alerts or []:
                try:
                    if isinstance(raw, bytes):
                        raw = raw.decode("utf-8")
                    alert = json.loads(raw)
                    if isinstance(alert, dict):
                        alerts.append(alert)
                except (TypeError, ValueError, json.JSONDecodeError):
                    continue
            return alerts
        except Exception as exc:
            logger.debug("ai_alerts_read_failed", error=str(exc))
            return []

    def reset_health(self) -> None:
        """Reset in-memory health counters, useful for tests and admin diagnostics."""
        self._health = {provider: {} for provider in AI_METRIC_PROVIDERS}

    def _build_request(
        self,
        model_name: str,
        contents: str,
        response_schema: type | None,
        structured_output_mode: str | None = None,
        max_output_tokens: int | None = None,
        system_instruction: str | None = None,
    ) -> tuple[str, genai_types.GenerateContentConfig | None]:
        if not response_schema:
            return contents, self._gemini_generation_config(
                max_output_tokens=max_output_tokens,
                system_instruction=system_instruction,
            )

        mode = structured_output_mode or "json_schema"
        if mode == "json_schema" and _supports_structured_output(model_name):
            return (
                contents,
                self._gemini_generation_config(
                    response_mime_type="application/json",
                    response_schema=response_schema,
                    max_output_tokens=max_output_tokens,
                    system_instruction=system_instruction,
                ),
            )
        if mode == "json_object" and _supports_structured_output(model_name):
            return (
                contents,
                self._gemini_generation_config(
                    response_mime_type="application/json",
                    max_output_tokens=max_output_tokens,
                    system_instruction=system_instruction,
                ),
            )

        schema = {}
        if hasattr(response_schema, "model_json_schema"):
            schema = response_schema.model_json_schema()

        fallback_contents = (
            f"{contents}\n\n"
            "Return only valid JSON. Do not include markdown fences, commentary, or prose. "
            "The JSON must match this schema:\n"
            f"{json.dumps(schema, separators=(',', ':'))}"
        )
        return fallback_contents, self._gemini_generation_config(
            max_output_tokens=max_output_tokens,
            system_instruction=system_instruction,
        )

    @staticmethod
    def _gemini_generation_config(
        *,
        response_mime_type: str | None = None,
        response_schema: type | None = None,
        max_output_tokens: int | None = None,
        system_instruction: str | None = None,
    ) -> genai_types.GenerateContentConfig | None:
        config: dict[str, Any] = {}
        if response_mime_type:
            config["response_mime_type"] = response_mime_type
        if response_schema is not None:
            # google-genai accepts a live Pydantic class or a plain JSON-schema
            # dict, but coerces our server-side WireSchemaShim into an EMPTY
            # Schema (silently dropping properties/required). Hand it the schema
            # dict so wire-transport requests carry the same schema as in-process.
            config["response_schema"] = (
                response_schema.model_json_schema()
                if isinstance(response_schema, WireSchemaShim)
                else response_schema
            )
        if max_output_tokens:
            config["max_output_tokens"] = max_output_tokens
        if system_instruction:
            # Native message-role separation: fixed instructions go in the system
            # role; untrusted scraped content stays in the user `contents`. This
            # makes prompt-injection in scraped data unable to masquerade as a
            # system directive on providers that honor a system role (Gemini).
            config["system_instruction"] = system_instruction
        if not config:
            return None
        return genai_types.GenerateContentConfig(**config)

    @staticmethod
    def _fold_system_instruction(system_instruction: str | None, contents: str) -> str:
        """Fallback for providers without a native system role: prepend the system
        instruction to the prompt. Behaviorally equivalent to embedding the
        instruction in the prompt (the prior behavior), so it never regresses
        output for providers that do not support a separate system message.
        """
        instruction = (system_instruction or "").strip()
        if not instruction:
            return contents
        return f"{instruction}\n\n{contents}"

    def _parse_response(self, response: Any, response_schema: type | None) -> object:
        """Parse LLM response with robust error handling and diagnostic logging."""
        return parse_response_with_schema(response, response_schema, logger=logger)

    # --- Provider-specific HTTP helpers ---

    def _openrouter_headers(self, credential: ProviderCredential | None = None) -> dict[str, str]:
        api_key = credential.api_key if credential else self._openrouter_api_key
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        if settings.OPENROUTER_SITE_URL:
            headers["HTTP-Referer"] = settings.OPENROUTER_SITE_URL
        if settings.OPENROUTER_APP_NAME:
            headers["X-Title"] = settings.OPENROUTER_APP_NAME
        return headers

    def _openrouter_payload(
        self,
        model_name: str,
        contents: str,
        response_schema: type | None,
        *,
        structured_output_mode: str | None = None,
        max_output_tokens: int | None = None,
        route_record: ProviderModelRecord | None = None,
    ) -> dict[str, Any]:
        request_contents, _config = self._build_request(
            model_name=model_name,
            contents=contents,
            response_schema=response_schema,
            structured_output_mode=structured_output_mode,
        )
        payload: dict[str, Any] = {
            "model": model_name,
            "messages": [{"role": "user", "content": request_contents}],
            "temperature": 0.1,
        }
        if max_output_tokens:
            payload["max_tokens"] = max_output_tokens
        if route_record is not None:
            provider_slug = route_record.provider_metadata.get("openrouter_provider_slug")
            provider_preferences: dict[str, Any] = {
                "allow_fallbacks": False,
                "require_parameters": True,
                "max_price": {"prompt": 0, "completion": 0},
            }
            if provider_slug:
                provider_preferences["only"] = [str(provider_slug)]
            payload["provider"] = provider_preferences
        if response_schema and structured_output_mode == "json_schema":
            schema = (
                response_schema.model_json_schema()
                if hasattr(response_schema, "model_json_schema")
                else {}
            )
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": getattr(response_schema, "__name__", "StructuredResponse"),
                    "strict": True,
                    "schema": schema,
                },
            }
        elif response_schema and structured_output_mode == "json_object":
            payload["response_format"] = {"type": "json_object"}
        return payload

    @staticmethod
    def _openrouter_choice_text(payload: dict[str, Any]) -> str:
        return openrouter_choice_text(payload)

    async def _generate_openrouter(
        self,
        model_name: str,
        contents: str,
        response_schema: type | None,
        *,
        structured_output_mode: str | None = None,
        max_output_tokens: int | None = None,
        timeout_seconds: float | None = None,
        route_record: ProviderModelRecord | None = None,
        credential: ProviderCredential | None = None,
    ) -> object:
        url = settings.OPENROUTER_BASE_URL.rstrip("/") + "/chat/completions"
        timeout = httpx.Timeout(connect=10, read=timeout_seconds or 90, write=30, pool=10)
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(
                url,
                headers=self._openrouter_headers(credential),
                json=self._openrouter_payload(
                    model_name,
                    contents,
                    response_schema,
                    structured_output_mode=structured_output_mode,
                    max_output_tokens=max_output_tokens,
                    route_record=route_record,
                ),
            )
            response.raise_for_status()

        text = self._openrouter_choice_text(response.json())
        if not response_schema:
            return text

        parsed_response = type("OpenRouterTextResponse", (), {"text": text, "parsed": None})()
        return self._parse_response(parsed_response, response_schema)

    def _nvidia_headers(self, credential: ProviderCredential | None = None) -> dict[str, str]:
        api_key = credential.api_key if credential else self._nvidia_api_key
        return {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    async def _generate_nvidia(
        self,
        model_name: str,
        contents: str,
        response_schema: type | None,
        *,
        structured_output_mode: str | None = None,
        max_output_tokens: int | None = None,
        timeout_seconds: float | None = None,
        credential: ProviderCredential | None = None,
    ) -> object:
        url = settings.NVIDIA_BASE_URL.rstrip("/") + "/chat/completions"
        timeout = httpx.Timeout(connect=10, read=timeout_seconds or 90, write=30, pool=10)

        payload = self._openrouter_payload(
            model_name,
            contents,
            response_schema,
            structured_output_mode=structured_output_mode,
            max_output_tokens=max_output_tokens or 1024,
        )

        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(
                url,
                headers=self._nvidia_headers(credential),
                json=payload,
            )
            response.raise_for_status()

        text = self._openrouter_choice_text(response.json())
        if not response_schema:
            return text

        parsed_response = type("NvidiaTextResponse", (), {"text": text, "parsed": None})()
        return self._parse_response(parsed_response, response_schema)

    def _cloudflare_headers(self, credential: ProviderCredential | None = None) -> dict[str, str]:
        api_key = credential.api_key if credential else self._cloudflare_api_key
        return {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    async def _generate_cloudflare(
        self,
        model_name: str,
        contents: str,
        response_schema: type | None,
        *,
        structured_output_mode: str | None = None,
        max_output_tokens: int | None = None,
        timeout_seconds: float | None = None,
        credential: ProviderCredential | None = None,
    ) -> object:
        base_url = settings.CLOUDFLARE_BASE_URL.replace(
            "{account_id}",
            (credential.account_id if credential and credential.account_id else self._cloudflare_account_id),
        ).rstrip("/")
        url = f"{base_url}/{model_name}"
        timeout = httpx.Timeout(connect=10, read=timeout_seconds or 90, write=30, pool=10)

        payload = self._openrouter_payload(
            model_name,
            contents,
            response_schema,
            structured_output_mode=structured_output_mode,
            max_output_tokens=max_output_tokens,
        )

        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(
                url,
                headers=self._cloudflare_headers(credential),
                json=payload,
            )
            response.raise_for_status()

        json_data = response.json()
        if not json_data.get("success"):
            raise ValueError(f"Cloudflare API error: {json_data.get('errors')}")

        result = json_data.get("result", {})
        if "response" in result:
            text = result["response"]
        else:
            text = self._openrouter_choice_text(result)

        if not response_schema:
            return text

        parsed_response = type("CloudflareTextResponse", (), {"text": text, "parsed": None})()
        return self._parse_response(parsed_response, response_schema)

    def _mistral_headers(self, credential: ProviderCredential | None = None) -> dict[str, str]:
        api_key = credential.api_key if credential else self._mistral_api_key
        return {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    async def _generate_mistral(
        self,
        model_name: str,
        contents: str,
        response_schema: type | None,
        *,
        structured_output_mode: str | None = None,
        max_output_tokens: int | None = None,
        timeout_seconds: float | None = None,
        credential: ProviderCredential | None = None,
    ) -> object:
        url = settings.MISTRAL_BASE_URL.rstrip("/") + "/chat/completions"
        timeout = httpx.Timeout(connect=10, read=timeout_seconds or 90, write=30, pool=10)

        payload = self._openrouter_payload(
            model_name,
            contents,
            response_schema,
            structured_output_mode=structured_output_mode,
            max_output_tokens=max_output_tokens,
        )

        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(
                url,
                headers=self._mistral_headers(credential),
                json=payload,
            )
            response.raise_for_status()

        text = self._openrouter_choice_text(response.json())
        if not response_schema:
            return text

        parsed_response = type("MistralTextResponse", (), {"text": text, "parsed": None})()
        return self._parse_response(parsed_response, response_schema)

    def _cerebras_headers(self, credential: ProviderCredential | None = None) -> dict[str, str]:
        api_key = credential.api_key if credential else self._cerebras_api_key
        return {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    async def _generate_cerebras(
        self,
        model_name: str,
        contents: str,
        response_schema: type | None,
        *,
        structured_output_mode: str | None = None,
        max_output_tokens: int | None = None,
        timeout_seconds: float | None = None,
        credential: ProviderCredential | None = None,
    ) -> object:
        url = settings.CEREBRAS_BASE_URL.rstrip("/") + "/chat/completions"
        timeout = httpx.Timeout(connect=10, read=timeout_seconds or 90, write=30, pool=10)

        payload = self._openrouter_payload(
            model_name,
            contents,
            response_schema,
            structured_output_mode=structured_output_mode,
            max_output_tokens=max_output_tokens,
        )

        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(
                url,
                headers=self._cerebras_headers(credential),
                json=payload,
            )
            response.raise_for_status()

        text = self._openrouter_choice_text(response.json())
        if not response_schema:
            return text

        parsed_response = type("CerebrasTextResponse", (), {"text": text, "parsed": None})()
        return self._parse_response(parsed_response, response_schema)

    def _opencodezen_headers(self, credential: ProviderCredential | None = None) -> dict[str, str]:
        api_key = credential.api_key if credential else self._opencodezen_api_key
        return {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    async def _generate_opencodezen(
        self,
        model_name: str,
        contents: str,
        response_schema: type | None,
        *,
        structured_output_mode: str | None = None,
        max_output_tokens: int | None = None,
        timeout_seconds: float | None = None,
        credential: ProviderCredential | None = None,
    ) -> object:
        url = settings.OPENCODEZEN_BASE_URL.rstrip("/") + "/chat/completions"
        timeout = httpx.Timeout(connect=10, read=timeout_seconds or 90, write=30, pool=10)

        payload = self._openrouter_payload(
            model_name,
            contents,
            response_schema,
            structured_output_mode=structured_output_mode,
            max_output_tokens=max_output_tokens,
        )

        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(
                url,
                headers=self._opencodezen_headers(credential),
                json=payload,
            )
            response.raise_for_status()

        text = self._openrouter_choice_text(response.json())
        if not response_schema:
            return text

        parsed_response = type("OpenCodeZenTextResponse", (), {"text": text, "parsed": None})()
        return self._parse_response(parsed_response, response_schema)

    def _groq_headers(self, credential: ProviderCredential | None = None) -> dict[str, str]:
        api_key = credential.api_key if credential else self._groq_api_key
        return {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    async def _generate_groq(
        self,
        model_name: str,
        contents: str,
        response_schema: type | None,
        *,
        structured_output_mode: str | None = None,
        max_output_tokens: int | None = None,
        timeout_seconds: float | None = None,
        credential: ProviderCredential | None = None,
    ) -> object:
        url = settings.GROQ_BASE_URL.rstrip("/") + "/chat/completions"
        timeout = httpx.Timeout(connect=10, read=timeout_seconds or 90, write=30, pool=10)

        payload = self._openrouter_payload(
            model_name,
            contents,
            response_schema,
            structured_output_mode=structured_output_mode,
            max_output_tokens=max_output_tokens,
        )

        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(
                url,
                headers=self._groq_headers(credential),
                json=payload,
            )
            response.raise_for_status()

        text = self._openrouter_choice_text(response.json())
        if not response_schema:
            return text

        parsed_response = type("GroqTextResponse", (), {"text": text, "parsed": None})()
        return self._parse_response(parsed_response, response_schema)

    def _cohere_headers(self, credential: ProviderCredential | None = None) -> dict[str, str]:
        api_key = credential.api_key if credential else self._cohere_api_key
        return {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    async def _generate_cohere(
        self,
        model_name: str,
        contents: str,
        response_schema: type | None,
        *,
        structured_output_mode: str | None = None,
        max_output_tokens: int | None = None,
        timeout_seconds: float | None = None,
        credential: ProviderCredential | None = None,
    ) -> object:
        url = settings.COHERE_BASE_URL.rstrip("/") + "/chat"
        timeout = httpx.Timeout(connect=10, read=timeout_seconds or 90, write=30, pool=10)

        payload = self._openrouter_payload(
            model_name,
            contents,
            response_schema,
            structured_output_mode=structured_output_mode,
            max_output_tokens=max_output_tokens,
        )

        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(
                url,
                headers=self._cohere_headers(credential),
                json=payload,
            )
            response.raise_for_status()

        json_data = response.json()
        message = json_data.get("message", {})
        content_list = message.get("content", [])
        text = ""
        if isinstance(content_list, list):
            text = "".join(
                item.get("text", "")
                for item in content_list
                if isinstance(item, dict) and item.get("type") == "text"
            )
        elif isinstance(content_list, str):
            text = content_list

        if not response_schema:
            return text

        parsed_response = type("CohereTextResponse", (), {"text": text, "parsed": None})()
        return self._parse_response(parsed_response, response_schema)

    def _github_models_headers(self, credential: ProviderCredential | None = None) -> dict[str, str]:
        api_key = credential.api_key if credential else self._github_models_token
        return {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2026-03-10",
        }

    async def _generate_github_models(
        self,
        model_name: str,
        contents: str,
        response_schema: type | None,
        *,
        structured_output_mode: str | None = None,
        max_output_tokens: int | None = None,
        timeout_seconds: float | None = None,
        credential: ProviderCredential | None = None,
    ) -> object:
        base_url = settings.GITHUB_MODELS_BASE_URL.rstrip("/")
        org = settings.GITHUB_MODELS_ORG.strip()
        if org:
            url = f"{base_url}/orgs/{org}/inference/chat/completions"
        else:
            url = f"{base_url}/inference/chat/completions"
        timeout = httpx.Timeout(connect=10, read=timeout_seconds or 90, write=30, pool=10)
        payload = self._openrouter_payload(
            model_name,
            contents,
            response_schema,
            structured_output_mode=structured_output_mode,
            max_output_tokens=max_output_tokens,
        )

        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(
                url,
                headers=self._github_models_headers(credential),
                json=payload,
            )
            response.raise_for_status()
            # Success-only: record the quota snapshot off the hot path AFTER
            # raise_for_status so an error response is recorded once (by the
            # error handler), not twice.
            self._schedule_background(
                self._record_provider_quota_snapshot(
                    provider="github_models",
                    model=model_name,
                    response=response,
                    credential_id=credential.credential_id if credential else None,
                ),
                label="quota_snapshot:github_models",
            )

        text = self._openrouter_choice_text(response.json())
        if not response_schema:
            return text
        parsed_response = type("GitHubModelsTextResponse", (), {"text": text, "parsed": None})()
        return self._parse_response(parsed_response, response_schema)

    def _huggingface_headers(self, credential: ProviderCredential | None = None) -> dict[str, str]:
        api_key = credential.api_key if credential else self._huggingface_token
        return {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    @staticmethod
    def _huggingface_routed_model_id(model_name: str) -> str:
        suffix = settings.AI_HUGGINGFACE_MODEL_SUFFIX.strip()
        if not suffix:
            return model_name
        leaf = model_name.rsplit("/", 1)[-1]
        if ":" in leaf:
            return model_name
        return f"{model_name}{suffix}"

    async def _generate_huggingface(
        self,
        model_name: str,
        contents: str,
        response_schema: type | None,
        *,
        structured_output_mode: str | None = None,
        max_output_tokens: int | None = None,
        timeout_seconds: float | None = None,
        credential: ProviderCredential | None = None,
    ) -> object:
        url = settings.HUGGINGFACE_BASE_URL.rstrip("/") + "/chat/completions"
        timeout = httpx.Timeout(connect=10, read=timeout_seconds or 90, write=30, pool=10)
        payload = self._openrouter_payload(
            self._huggingface_routed_model_id(model_name),
            contents,
            response_schema,
            structured_output_mode=structured_output_mode,
            max_output_tokens=max_output_tokens,
        )

        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(
                url,
                headers=self._huggingface_headers(credential),
                json=payload,
            )
            response.raise_for_status()
            # Success-only: record the quota snapshot off the hot path AFTER
            # raise_for_status so an error response is recorded once (by the
            # error handler), not twice.
            self._schedule_background(
                self._record_provider_quota_snapshot(
                    provider="huggingface",
                    model=model_name,
                    response=response,
                    credential_id=credential.credential_id if credential else None,
                ),
                label="quota_snapshot:huggingface",
            )

        text = self._openrouter_choice_text(response.json())
        if not response_schema:
            return text
        parsed_response = type("HuggingFaceTextResponse", (), {"text": text, "parsed": None})()
        return self._parse_response(parsed_response, response_schema)

    def _vercel_ai_gateway_headers(
        self,
        credential: ProviderCredential | None = None,
    ) -> dict[str, str]:
        api_key = credential.api_key if credential else self._vercel_ai_gateway_api_key
        return {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    async def _generate_vercel_ai_gateway(
        self,
        model_name: str,
        contents: str,
        response_schema: type | None,
        *,
        structured_output_mode: str | None = None,
        max_output_tokens: int | None = None,
        timeout_seconds: float | None = None,
        credential: ProviderCredential | None = None,
    ) -> object:
        url = settings.VERCEL_AI_GATEWAY_BASE_URL.rstrip("/") + "/chat/completions"
        timeout = httpx.Timeout(connect=10, read=timeout_seconds or 90, write=30, pool=10)
        payload = self._openrouter_payload(
            model_name,
            contents,
            response_schema,
            structured_output_mode=structured_output_mode,
            max_output_tokens=max_output_tokens,
        )

        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(
                url,
                headers=self._vercel_ai_gateway_headers(credential),
                json=payload,
            )
            response.raise_for_status()
            # Success-only: record the quota snapshot off the hot path AFTER
            # raise_for_status so an error response is recorded once (by the
            # error handler), not twice.
            self._schedule_background(
                self._record_provider_quota_snapshot(
                    provider="vercel_ai_gateway",
                    model=model_name,
                    response=response,
                    credential_id=credential.credential_id if credential else None,
                ),
                label="quota_snapshot:vercel_ai_gateway",
            )

        text = self._openrouter_choice_text(response.json())
        if not response_schema:
            return text
        parsed_response = type("VercelAIGatewayTextResponse", (), {"text": text, "parsed": None})()
        return self._parse_response(parsed_response, response_schema)

    def _zai_headers(self, credential: ProviderCredential | None = None) -> dict[str, str]:
        api_key = credential.api_key if credential else self._zai_api_key
        return {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    async def _generate_zai(
        self,
        model_name: str,
        contents: str,
        response_schema: type | None,
        *,
        structured_output_mode: str | None = None,
        max_output_tokens: int | None = None,
        timeout_seconds: float | None = None,
        credential: ProviderCredential | None = None,
    ) -> object:
        url = settings.ZAI_BASE_URL.rstrip("/") + "/chat/completions"
        timeout = httpx.Timeout(connect=10, read=timeout_seconds or 90, write=30, pool=10)
        payload = self._openrouter_payload(
            model_name,
            contents,
            response_schema,
            structured_output_mode=structured_output_mode,
            max_output_tokens=max_output_tokens,
        )

        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(
                url,
                headers=self._zai_headers(credential),
                json=payload,
            )
            response.raise_for_status()
            # Success-only: record the quota snapshot off the hot path AFTER
            # raise_for_status so an error response is recorded once (by the
            # error handler), not twice.
            self._schedule_background(
                self._record_provider_quota_snapshot(
                    provider="zai",
                    model=model_name,
                    response=response,
                    credential_id=credential.credential_id if credential else None,
                ),
                label="quota_snapshot:zai",
            )

        text = self._openrouter_choice_text(response.json())
        if not response_schema:
            return text
        parsed_response = type("ZAITextResponse", (), {"text": text, "parsed": None})()
        return self._parse_response(parsed_response, response_schema)

    def _llm7_headers(self, credential: ProviderCredential | None = None) -> dict[str, str]:
        api_key = credential.api_key if credential else self._llm7_api_key
        return {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    async def _generate_llm7(
        self,
        model_name: str,
        contents: str,
        response_schema: type | None,
        *,
        structured_output_mode: str | None = None,
        max_output_tokens: int | None = None,
        timeout_seconds: float | None = None,
        credential: ProviderCredential | None = None,
    ) -> object:
        url = settings.LLM7_BASE_URL.rstrip("/") + "/chat/completions"
        timeout = httpx.Timeout(connect=10, read=timeout_seconds or 90, write=30, pool=10)
        payload = self._openrouter_payload(
            model_name,
            contents,
            response_schema,
            structured_output_mode=structured_output_mode,
            max_output_tokens=max_output_tokens,
        )

        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(
                url,
                headers=self._llm7_headers(credential),
                json=payload,
            )
            response.raise_for_status()
            # Success-only: record the quota snapshot off the hot path AFTER
            # raise_for_status so an error response is recorded once (by the
            # error handler), not twice.
            self._schedule_background(
                self._record_provider_quota_snapshot(
                    provider="llm7",
                    model=model_name,
                    response=response,
                    credential_id=credential.credential_id if credential else None,
                ),
                label="quota_snapshot:llm7",
            )

        text = self._openrouter_choice_text(response.json())
        if not response_schema:
            return text
        parsed_response = type("LLM7TextResponse", (), {"text": text, "parsed": None})()
        return self._parse_response(parsed_response, response_schema)

    def _kilocode_headers(self, credential: ProviderCredential | None = None) -> dict[str, str]:
        api_key = credential.api_key if credential else self._kilocode_api_key
        return {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    async def _generate_kilocode(
        self,
        model_name: str,
        contents: str,
        response_schema: type | None,
        *,
        structured_output_mode: str | None = None,
        max_output_tokens: int | None = None,
        timeout_seconds: float | None = None,
        credential: ProviderCredential | None = None,
    ) -> object:
        url = settings.KILOCODE_BASE_URL.rstrip("/") + "/chat/completions"
        timeout = httpx.Timeout(connect=10, read=timeout_seconds or 90, write=30, pool=10)
        payload = self._openrouter_payload(
            model_name,
            contents,
            response_schema,
            structured_output_mode="json_prompt" if response_schema else structured_output_mode,
            max_output_tokens=max_output_tokens,
        )

        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(
                url,
                headers=self._kilocode_headers(credential),
                json=payload,
            )
            response.raise_for_status()
            # Success-only: record the quota snapshot off the hot path AFTER
            # raise_for_status so an error response is recorded once (by the
            # error handler), not twice.
            self._schedule_background(
                self._record_provider_quota_snapshot(
                    provider="kilocode",
                    model=model_name,
                    response=response,
                    credential_id=credential.credential_id if credential else None,
                ),
                label="quota_snapshot:kilocode",
            )

        text = self._openrouter_choice_text(response.json())
        if not response_schema:
            return text
        parsed_response = type("KilocodeTextResponse", (), {"text": text, "parsed": None})()
        return self._parse_response(parsed_response, response_schema)

    def _ollama_cloud_headers(self, credential: ProviderCredential | None = None) -> dict[str, str]:
        api_key = credential.api_key if credential else self._ollama_api_key
        return {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    @staticmethod
    def _ollama_cloud_message_text(payload: dict[str, Any]) -> str:
        return ollama_cloud_message_text(payload)

    async def _generate_ollama_cloud(
        self,
        model_name: str,
        contents: str,
        response_schema: type | None,
        *,
        structured_output_mode: str | None = None,
        max_output_tokens: int | None = None,
        timeout_seconds: float | None = None,
        credential: ProviderCredential | None = None,
    ) -> object:
        url = settings.OLLAMA_CLOUD_BASE_URL.rstrip("/") + "/chat"
        timeout = httpx.Timeout(connect=10, read=timeout_seconds or 90, write=30, pool=10)
        request_contents, _config = self._build_request(
            model_name=model_name,
            contents=contents,
            response_schema=response_schema,
            structured_output_mode=structured_output_mode,
        )
        options: dict[str, Any] = {"temperature": 0.1}
        if max_output_tokens:
            options["num_predict"] = max_output_tokens
        payload: dict[str, Any] = {
            "model": model_name,
            "messages": [{"role": "user", "content": request_contents}],
            "stream": False,
            "options": options,
        }

        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(
                url,
                headers=self._ollama_cloud_headers(credential),
                json=payload,
            )
            response.raise_for_status()
            # Success-only: record the quota snapshot off the hot path AFTER
            # raise_for_status so an error response is recorded once (by the
            # error handler), not twice.
            self._schedule_background(
                self._record_provider_quota_snapshot(
                    provider="ollama_cloud",
                    model=model_name,
                    response=response,
                    credential_id=credential.credential_id if credential else None,
                ),
                label="quota_snapshot:ollama_cloud",
            )

        text = self._ollama_cloud_message_text(response.json())
        if not response_schema:
            return text
        parsed_response = type("OllamaCloudTextResponse", (), {"text": text, "parsed": None})()
        return self._parse_response(parsed_response, response_schema)

    # --- Persistence and metrics ---

    async def _record_provider_quota_snapshot(
        self,
        *,
        provider: str,
        model: str,
        response: httpx.Response | None = None,
        error: str | None = None,
        credential_id: str | None = None,
    ) -> None:
        # Success-path callers fire this off the hot path via _schedule_background
        # so the DB/Redis round-trips below never serialize provider throughput
        # against the concurrency semaphore. httpx keeps response.headers /
        # response.status_code populated after the client closes (only streamed
        # body would require the live connection), so reading them here is safe.
        headers = response.headers if response is not None else {}
        quota_headers = self._normalized_quota_headers(headers)
        status_code = response.status_code if response is not None else None
        model_state = self._get_state(provider, model, credential_id) or ProviderStateSnapshot(
            provider=provider,
            credential_id=credential_id,
            model_id=model,
        )
        provider_state = self._get_state(provider, credential_id=credential_id) or ProviderStateSnapshot(
            provider=provider,
            credential_id=credential_id,
        )
        # Stamp the state-lane copies with recorded_at so _quota_headroom_score
        # can age out rate-limit-era signals instead of honoring them forever
        # (R16). The raw headers (without the synthetic stamp) still feed the
        # admin-facing snapshot below, which carries its own updated_at.
        stamped_quota_headers = dict(quota_headers)
        if stamped_quota_headers:
            stamped_quota_headers[QUOTA_HEADERS_RECORDED_AT_KEY] = str(round(time.time(), 3))
        updated_model_state = self._set_state(
            replace(model_state, quota_headers=dict(stamped_quota_headers))
        )
        updated_provider_state = self._set_state(
            replace(provider_state, quota_headers=dict(stamped_quota_headers))
        )
        await self._persist_provider_state(snapshots=[updated_model_state, updated_provider_state])
        snapshot = {
            "provider": provider,
            "credential_id": credential_id,
            "model": model,
            "updated_at": time.time(),
            "status_code": status_code,
            "headers": quota_headers,
            "error": error[:500] if error else None,
        }
        quota_field = self._quota_field(provider, credential_id)
        # Only field-atomic stores below (per-field durable key + redis hash
        # field). The whole-aggregate RuntimeState row was dropped (R16): its
        # read-modify-write was guarded by a process-local asyncio.Lock while
        # 5+ worker processes wrote it, losing each other's lanes;
        # get_provider_inventory now assembles the aggregate from these
        # field-atomic stores instead.
        await set_runtime_state(
            f"{AI_PROVIDER_QUOTA_REDIS_KEY}:{quota_field}",
            snapshot,
            ttl_seconds=AI_PROVIDER_QUOTA_TTL_SECONDS,
        )
        try:
            from llm_gateway._host import redis_client

            await asyncio.wait_for(
                redis_client.hset(
                    AI_PROVIDER_QUOTA_REDIS_KEY,
                    quota_field,
                    json.dumps(snapshot),
                ),
                timeout=0.5,
            )
        except Exception as exc:
            logger.debug("ai_provider_quota_snapshot_failed", error=str(exc))

    @staticmethod
    def _normalized_quota_headers(headers: Any) -> dict[str, str]:
        wanted = {
            "x-ratelimit-limit",
            "x-ratelimit-remaining",
            "x-ratelimit-reset",
            "x-ratelimit-limit-requests",
            "x-ratelimit-remaining-requests",
            "x-ratelimit-reset-requests",
            "x-ratelimit-limit-tokens",
            "x-ratelimit-remaining-tokens",
            "x-ratelimit-reset-tokens",
            "retry-after",
            "ratelimit-limit",
            "ratelimit-remaining",
            "ratelimit-reset",
            "x-vercel-ai-gateway-request-id",
            "x-vercel-ai-gateway-cost",
            "x-vercel-ai-gateway-credits-remaining",
            "x-vercel-id",
        }
        normalized: dict[str, str] = {}
        for key in wanted:
            value = headers.get(key) if headers is not None else None
            if value is not None:
                normalized[key.lower()] = str(value)
        return normalized

    async def _persist_health(self) -> None:
        """Persist latest model health so API/admin can see worker-side failures."""
        payload = {
            "source": "worker",
            "updated_at": time.time(),
            "models": self.get_health(),
        }
        await set_runtime_state(
            MODEL_HEALTH_REDIS_KEY,
            payload,
            ttl_seconds=MODEL_HEALTH_TTL_SECONDS,
        )
        try:
            from llm_gateway._host import redis_client

            await asyncio.wait_for(
                redis_client.set(
                    MODEL_HEALTH_REDIS_KEY,
                    json.dumps(payload),
                    ex=MODEL_HEALTH_TTL_SECONDS,
                ),
                timeout=0.5,
            )
        except Exception as exc:
            logger.debug("ai_model_health_persist_failed", error=str(exc))

    @staticmethod
    def _duration_ms(started_at: float) -> float:
        return round((time.perf_counter() - started_at) * 1000, 2)

    async def _record_generation_metric(
        self,
        *,
        provider: str,
        model: str,
        schema_name: str | None,
        feature_name: str | None,
        credential_id: str | None = None,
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
    ) -> None:
        """Persist aggregate generation metrics without blocking model fallback."""
        await record_generation_metric(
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
            logger=logger,
        )

    async def _persist_health_and_metric(
        self,
        *,
        provider: str,
        model: str,
        schema_name: str | None,
        feature_name: str | None,
        credential_id: str | None = None,
        routing_profile: str | None = None,
        requested_capabilities: set[str] | None = None,
        structured_output_mode: str | None = None,
        fallback_rank: int | None = None,
        failure_kind: str | None = None,
        success: bool,
        duration_ms: float,
        error: str | None = None,
    ) -> None:
        await self._persist_health()
        state = self._get_state(provider, model, credential_id)
        await self._record_generation_metric(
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
            cooldown_until=state.cooldown_until if state else None,
            quota_headers=state.quota_headers if state else {},
            success=success,
            duration_ms=duration_ms,
            error=error,
        )

    # --- Alert system ---

    async def _maybe_raise_alert(
        self, *, provider: str, model: str, error: str, alert_type: str
    ) -> None:
        """Push an alert to Redis for the admin dashboard if threshold exceeded."""
        timestamp = time.time()
        normalized_error = _normalized_alert_error(error)
        alert = {
            "id": _alert_id_for_signature(
                alert_type=alert_type,
                provider=provider,
                model=model,
                error=normalized_error,
            ),
            "type": alert_type,
            "provider": provider,
            "model": model,
            "error": normalized_error,
            "timestamp": timestamp,
            "acknowledged": False,
        }
        try:
            from llm_gateway._host import redis_client

            first_log_for_signature: bool | None = None
            try:
                first_log_for_signature = bool(
                    await asyncio.wait_for(
                        redis_client.set(
                            f"{AI_ALERT_REDIS_KEY}:raised:{alert['id']}",
                            "1",
                            ex=AI_ALERT_TTL_SECONDS,
                            nx=True,
                        ),
                        timeout=0.5,
                    )
                )
            except Exception as exc:
                logger.debug("ai_alert_log_dedupe_failed", error=str(exc))

            raw_alerts = await asyncio.wait_for(
                redis_client.lrange(AI_ALERT_REDIS_KEY, 0, AI_ALERT_EVENT_LIMIT - 1),
                timeout=0.5,
            )
            cached_alerts = []
            refreshed_existing = False
            for raw in raw_alerts or []:
                try:
                    if isinstance(raw, bytes):
                        raw = raw.decode("utf-8")
                    cached_alert = json.loads(raw)
                    if isinstance(cached_alert, dict) and cached_alert.get("id") == alert["id"]:
                        refreshed_existing = True
                        if cached_alert.get("acknowledged"):
                            alert["acknowledged"] = True
                        continue
                    cached_alerts.append(json.dumps(cached_alert))
                except (TypeError, ValueError, json.JSONDecodeError):
                    continue
            await persist_ai_alert(alert)

            pipeline = redis_client.pipeline(transaction=False)
            pipeline.delete(AI_ALERT_REDIS_KEY)
            pipeline.rpush(AI_ALERT_REDIS_KEY, json.dumps(alert))
            for cached_alert in cached_alerts[: AI_ALERT_EVENT_LIMIT - 1]:
                pipeline.rpush(AI_ALERT_REDIS_KEY, cached_alert)
            pipeline.ltrim(AI_ALERT_REDIS_KEY, 0, AI_ALERT_EVENT_LIMIT - 1)
            pipeline.expire(AI_ALERT_REDIS_KEY, AI_ALERT_TTL_SECONDS)
            await asyncio.wait_for(pipeline.execute(), timeout=0.5)
            should_warn = (
                first_log_for_signature
                if first_log_for_signature is not None
                else not refreshed_existing
            )
            log_method = logger.warning if should_warn else logger.debug
            log_method(
                "ai_admin_alert_raised" if should_warn else "ai_admin_alert_refreshed",
                alert_type=alert_type,
                provider=provider,
                model=model,
                error=normalized_error[:200],
            )
        except Exception as exc:
            await persist_ai_alert(alert)
            logger.debug("ai_alert_persist_failed", error=str(exc))

    # --- Availability and circuit breakers ---

    @staticmethod
    def _classify_http_failure(status_code: int, body: str) -> AvailabilityStatus:
        body_lower = body.lower()
        if any(
            token in body_lower
            for token in ("terms acceptance", "terms required", "model_terms_required")
        ):
            return AvailabilityStatus.AUTH_FAILED
        if any(
            token in body_lower
            for token in (
                "insufficient credits",
                "purchase credits",
                "restricted access",
                "free credits",
                "paid credits",
                "requires a subscription",
                "subscription required",
                "upgrade for access",
            )
        ):
            return AvailabilityStatus.QUOTA_EXHAUSTED
        if status_code == 401:
            return AvailabilityStatus.AUTH_FAILED
        if status_code == 402:
            if any(
                token in body_lower
                for token in (
                    "quota",
                    "credit",
                    "limit",
                    "billing",
                    "payment",
                    "subscription",
                    "upgrade",
                )
            ):
                return AvailabilityStatus.QUOTA_EXHAUSTED
            return AvailabilityStatus.PROVIDER_ERROR
        if status_code == 403:
            if any(
                token in body_lower
                for token in (
                    "quota",
                    "credit",
                    "limit",
                    "billing",
                    "payment",
                    "subscription",
                    "upgrade",
                )
            ):
                return AvailabilityStatus.QUOTA_EXHAUSTED
            if any(
                token in body_lower
                for token in ("auth", "permission", "forbidden", "key", "entitlement")
            ):
                return AvailabilityStatus.AUTH_FAILED
            return AvailabilityStatus.PROVIDER_ERROR
        if status_code == 422:
            return AvailabilityStatus.CAPABILITY_MISMATCH
        if status_code == 429:
            return AvailabilityStatus.RATE_LIMITED
        if status_code == 503 and any(
            token in body_lower
            for token in (
                "quota",
                "credit",
                "limit",
                "billing",
                "payment",
                "subscription",
                "upgrade",
            )
        ):
            return AvailabilityStatus.QUOTA_EXHAUSTED
        if status_code >= 500:
            return AvailabilityStatus.PROVIDER_ERROR
        return AvailabilityStatus.PROVIDER_ERROR

    @staticmethod
    def _classify_sdk_failure(error: str) -> AvailabilityStatus:
        error_lower = error.lower()
        if (
            "429" in error_lower
            or "resource_exhausted" in error_lower
            or "rate limit" in error_lower
        ):
            return AvailabilityStatus.RATE_LIMITED
        if any(
            token in error_lower
            for token in (
                "api key not valid",
                "permission_denied",
                "unauthorized",
                "terms acceptance",
                "terms required",
                "model_terms_required",
            )
        ):
            return AvailabilityStatus.AUTH_FAILED
        if any(
            token in error_lower
            for token in (
                "quota",
                "credit",
                "billing",
                "payment required",
                "prepayment",
                "subscription",
                "upgrade for access",
                "restricted access",
            )
        ):
            return AvailabilityStatus.QUOTA_EXHAUSTED
        return AvailabilityStatus.PROVIDER_ERROR

    def _backoff_seconds_for_failure(
        self,
        availability: AvailabilityStatus,
        error: str,
        response: httpx.Response | None = None,
    ) -> float:
        # Provider-supplied backoffs are capped at the circuit-breaker window so a
        # bogus/huge retry-after or reset header cannot un-route a model for years.
        cap = float(self._circuit_breaker_seconds)
        if response is not None and response.headers.get("retry-after"):
            try:
                return min(cap, max(1.0, float(response.headers["retry-after"])))
            except ValueError:
                pass
        if response is not None:
            reset_seconds = self._seconds_until_rate_limit_reset(response.headers)
            if reset_seconds is not None:
                return min(cap, reset_seconds)
        if availability == AvailabilityStatus.RATE_LIMITED:
            return float(_rate_limit_backoff_seconds(error))
        if availability == AvailabilityStatus.AUTH_FAILED:
            return 0.0
        if availability == AvailabilityStatus.QUOTA_EXHAUSTED:
            return float(self._circuit_breaker_seconds)
        if availability == AvailabilityStatus.CAPABILITY_MISMATCH:
            return float(24 * 60 * 60)
        return float(min(self._circuit_breaker_seconds, DEFAULT_BACKOFF_SECONDS))

    @staticmethod
    def _seconds_until_rate_limit_reset(headers: Any) -> float | None:
        for key in (
            "x-ratelimit-reset",
            "x-ratelimit-reset-requests",
            "x-ratelimit-reset-tokens",
            "ratelimit-reset",
        ):
            raw = headers.get(key) if headers is not None else None
            if not raw:
                continue
            try:
                value = float(raw)
            except (TypeError, ValueError):
                continue
            now = time.time()
            # A value implausibly large to be a relative delta (> ~11.6 days) is an
            # absolute Unix-epoch reset timestamp. Always convert epochs via
            # (value - now) — clamped to >= 1.0 — so a stale/at-now epoch (window
            # reset in-flight or forward clock skew) is a ~1s retry, NOT a ~1.7e9s
            # (~54 year) "delta" that would effectively ban the model forever.
            if value > 1_000_000:
                return max(1.0, value - now)
            if value > 0:
                return max(1.0, value)
        return None

    @staticmethod
    def _ewma(old: float | None, new: float, alpha: float = 0.3) -> float:
        if old is None:
            return new
        return (alpha * new) + ((1.0 - alpha) * old)

    @staticmethod
    def _strip_transient_quota_headers(headers: dict[str, str]) -> dict[str, str]:
        """Drop rate-limit-era signals (retry-after / remaining / reset) from a
        lane's quota headers, keeping static context (limits, gateway ids)."""
        if not headers:
            return headers
        return {
            key: value
            for key, value in headers.items()
            if key not in TRANSIENT_QUOTA_HEADER_KEYS
        }

    @staticmethod
    def _admin_quota_headers(headers: dict[str, str] | None) -> dict[str, str]:
        """State-lane quota_headers minus internal bookkeeping keys: admin
        inventory payloads must expose only raw API response headers, not the
        recorded_at freshness stamp."""
        if not headers:
            return {}
        return {
            key: value
            for key, value in headers.items()
            if key != QUOTA_HEADERS_RECORDED_AT_KEY
        }

    def _record_schema_mode_result(
        self,
        provider: str,
        model_name: str,
        structured_output_mode: str | None,
        *,
        success: bool,
        credential_id: str | None = None,
    ) -> None:
        if not structured_output_mode:
            return
        current = self._get_state(provider, model_name, credential_id) or ProviderStateSnapshot(
            provider=provider,
            credential_id=credential_id,
            model_id=model_name,
        )
        stats = dict(current.schema_mode_success_ewma)
        stats[structured_output_mode] = round(
            self._ewma(stats.get(structured_output_mode), 1.0 if success else 0.0),
            4,
        )
        self._set_state(replace(current, schema_mode_success_ewma=stats))

    def _mark_model_success(
        self,
        provider: str,
        model_name: str,
        *,
        latency_ms: float | None = None,
        structured_output_mode: str | None = None,
        credential_id: str | None = None,
    ) -> None:
        health = self._health.setdefault(provider, {}).setdefault(
            self._tracking_model_name(model_name, credential_id),
            ModelHealth(name=model_name),
        )
        health.mark_success()
        if credential_id is None:
            self._provider_availability[provider] = AvailabilityStatus.AVAILABLE
        self._model_availability[
            self._availability_key(provider, model_name, credential_id)
        ] = AvailabilityStatus.AVAILABLE
        now = time.time()
        model_state = self._get_state(provider, model_name, credential_id) or ProviderStateSnapshot(
            provider=provider,
            credential_id=credential_id,
            model_id=model_name,
        )
        provider_state = self._get_state(provider, credential_id=credential_id) or ProviderStateSnapshot(
            provider=provider,
            credential_id=credential_id,
        )
        self._set_state(
            replace(
                model_state,
                availability_status=AvailabilityStatus.AVAILABLE,
                failure_kind=None,
                failure_count=0,
                cooldown_until=None,
                last_success_at=now,
                latency_ewma_ms=round(
                    self._ewma(model_state.latency_ewma_ms, latency_ms or 0.0),
                    2,
                )
                if latency_ms is not None
                else model_state.latency_ewma_ms,
                success_ewma=round(self._ewma(model_state.success_ewma, 1.0), 4),
                # A success proves the rate-limit era ended: drop frozen
                # retry-after / remaining / reset signals from both lanes (R16)
                # — 9 of 16 providers only record headers from error responses,
                # so nothing else would ever heal them.
                quota_headers=self._strip_transient_quota_headers(
                    model_state.quota_headers
                ),
            )
        )
        self._set_state(
            replace(
                provider_state,
                availability_status=AvailabilityStatus.AVAILABLE,
                failure_kind=None,
                failure_count=0,
                cooldown_until=None,
                last_success_at=now,
                success_ewma=round(self._ewma(provider_state.success_ewma, 1.0), 4),
                quota_headers=self._strip_transient_quota_headers(
                    provider_state.quota_headers
                ),
            )
        )
        self._record_schema_mode_result(
            provider,
            model_name,
            structured_output_mode,
            success=True,
            credential_id=credential_id,
        )
        self._update_record_runtime_state(
            provider,
            model_name,
            availability=AvailabilityStatus.AVAILABLE,
            success=True,
        )

    def _provider_lane_outage(self, provider: str, credential_id: str | None) -> bool:
        """True when every ATTEMPTED model in the failing (provider, credential)
        lane is unavailable, across at least ``_failure_threshold`` distinct
        models — the trigger for the provider-lane cooldown escalation.

        R16: the previous check ran ``all()`` over the ENTIRE provider health
        map, but ``set_dynamic_records`` seeds a zero-request ``ModelHealth``
        for every catalog record under the UNPREFIXED routing_key, and
        multi-credential lanes track attempts under ``credential:model`` keys —
        so the all-models-down escalation could never fire (no provider-wide
        breaker existed for non-auth outages). Scope the check to the failing
        lane's tracking keys, count only attempted entries, and require a
        minimum distinct-model count so a single failing model (or an unseeded
        registry) cannot cool the whole lane.
        """
        lane_prefix = f"{credential_id}:" if credential_id else None
        credential_prefixes: tuple[str, ...] = ()
        if lane_prefix is None:
            credential_prefixes = tuple(
                f"{credential.credential_id}:"
                for credential in self._credentials_for_provider(provider)
                if credential.credential_id
            )
        attempted = 0
        for tracking_key, model_health in self._health.get(provider, {}).items():
            if lane_prefix is not None:
                if not tracking_key.startswith(lane_prefix):
                    continue
            elif credential_prefixes and tracking_key.startswith(credential_prefixes):
                continue
            if model_health.total_requests <= 0:
                continue
            if model_health.is_available:
                return False
            attempted += 1
        return attempted >= self._failure_threshold

    def _mark_model_failure(
        self,
        provider: str,
        model_name: str,
        error: str,
        availability: AvailabilityStatus,
        *,
        is_rate_limit: bool,
        backoff_seconds: float,
        structured_output_mode: str | None = None,
        requested_capabilities: set[str] | None = None,
        credential_id: str | None = None,
    ) -> None:
        health = self._health.setdefault(provider, {}).setdefault(
            self._tracking_model_name(model_name, credential_id),
            ModelHealth(name=model_name),
        )
        health.mark_failure(
            error,
            backoff_seconds=backoff_seconds,
            is_rate_limit=is_rate_limit,
        )
        if health.consecutive_non_ratelimit_failures >= self._failure_threshold:
            health.available_after = max(
                health.available_after,
                time.time() + self._circuit_breaker_seconds,
            )
        self._model_availability[
            self._availability_key(provider, model_name, credential_id)
        ] = availability
        now = time.time()
        current_state = self._get_state(provider, model_name, credential_id) or ProviderStateSnapshot(
            provider=provider,
            credential_id=credential_id,
            model_id=model_name,
        )
        failure_count = current_state.failure_count + 1
        cooldown_until = time.time() + backoff_seconds if backoff_seconds else None
        if health.consecutive_non_ratelimit_failures >= self._failure_threshold:
            cooldown_until = max(
                cooldown_until or 0,
                time.time() + self._circuit_breaker_seconds,
            )
        failure_kind = availability.value
        if availability == AvailabilityStatus.CAPABILITY_MISMATCH:
            required = sorted(requested_capabilities or set())
            if required:
                failure_kind = f"capability_mismatch:{required[0]}"
        self._set_state(
            replace(
                current_state,
                availability_status=availability,
                failure_kind=failure_kind,
                failure_count=failure_count,
                cooldown_until=cooldown_until,
                last_failure_at=now,
                success_ewma=round(self._ewma(current_state.success_ewma, 0.0), 4),
            )
        )
        self._record_schema_mode_result(
            provider,
            model_name,
            structured_output_mode,
            success=False,
            credential_id=credential_id,
        )
        self._update_record_runtime_state(
            provider,
            model_name,
            availability=availability,
            success=False,
        )
        if availability == AvailabilityStatus.AUTH_FAILED:
            if credential_id is None:
                self._provider_availability[provider] = AvailabilityStatus.AUTH_FAILED
            provider_state = self._get_state(provider, credential_id=credential_id) or ProviderStateSnapshot(
                provider=provider,
                credential_id=credential_id,
            )
            self._set_state(
                replace(
                    provider_state,
                    availability_status=AvailabilityStatus.AUTH_FAILED,
                    failure_kind=availability.value,
                    failure_count=provider_state.failure_count + 1,
                    last_failure_at=now,
                )
            )
        elif self._provider_lane_outage(provider, credential_id):
            if credential_id is None:
                self._provider_availability[provider] = availability
            provider_state = self._get_state(provider, credential_id=credential_id) or ProviderStateSnapshot(
                provider=provider,
                credential_id=credential_id,
            )
            self._set_state(
                replace(
                    provider_state,
                    availability_status=availability,
                    failure_kind=availability.value,
                    failure_count=provider_state.failure_count + 1,
                    cooldown_until=cooldown_until,
                    last_failure_at=now,
                    success_ewma=round(self._ewma(provider_state.success_ewma, 0.0), 4),
                )
            )

    def _update_record_runtime_state(
        self,
        provider: str,
        model_name: str,
        *,
        availability: AvailabilityStatus,
        success: bool,
    ) -> None:
        records = self._dynamic_records.get(provider)
        if not records:
            return
        now = time.time()
        updated_records: list[ProviderModelRecord] = []
        for record in records:
            if record.routing_key != model_name and record.model_id != model_name:
                updated_records.append(record)
                continue
            updated_records.append(
                replace(
                    record,
                    availability_status=availability,
                    last_success_at=now if success else record.last_success_at,
                    last_failure_at=record.last_failure_at if success else now,
                    last_failure_kind=None if success else availability.value,
                    certification_status=(
                        CertificationStatus.CERTIFIED
                        if success
                        else (
                            CertificationStatus.FAILED
                            if availability
                            in {
                                AvailabilityStatus.AUTH_FAILED,
                                AvailabilityStatus.QUOTA_EXHAUSTED,
                                AvailabilityStatus.PROVIDER_ERROR,
                            }
                            else record.certification_status
                        )
                    ),
                    certified_at=now if success else record.certified_at,
                    certification_error_kind=None if success else availability.value,
                )
            )
        self._dynamic_records[provider] = updated_records

    def disable_provider(
        self,
        provider: str,
        reason: str = "manual_off",
        credential_id: str | None = None,
    ) -> None:
        provider = provider.strip()
        if not provider:
            return
        disabled_reason = reason or "manual_off"
        if credential_id:
            credential = self._credential_by_id(provider, credential_id)
            if credential is None:
                return
            credential_id = credential.credential_id
        else:
            self._manual_disabled_providers[provider] = disabled_reason
            self._provider_availability[provider] = AvailabilityStatus.MANUALLY_DISABLED
        current = self._get_state(provider, credential_id=credential_id) or ProviderStateSnapshot(
            provider=provider,
            credential_id=credential_id,
        )
        self._set_state(
            replace(
                current,
                availability_status=AvailabilityStatus.MANUALLY_DISABLED,
                failure_kind="manually_disabled",
                manual_disabled_reason=disabled_reason,
            )
        )

    def enable_provider(self, provider: str, credential_id: str | None = None) -> None:
        provider = provider.strip()
        if credential_id:
            credential = self._credential_by_id(provider, credential_id)
            if credential is None:
                return
            credential_id = credential.credential_id
        else:
            self._manual_disabled_providers.pop(provider, None)
            if self._provider_availability.get(provider) == AvailabilityStatus.MANUALLY_DISABLED:
                self._provider_availability.pop(provider, None)
        state = self._get_state(provider, credential_id=credential_id)
        if state:
            self._set_state(
                replace(
                    state,
                    availability_status=AvailabilityStatus.UNKNOWN,
                    failure_kind=None,
                    cooldown_until=None,
                    manual_disabled_reason=None,
                )
            )

    def clear_circuit_breaker(
        self,
        *,
        provider: str,
        model_id: str | None = None,
        credential_id: str | None = None,
    ) -> bool:
        provider = provider.strip()
        if not provider:
            return False
        if credential_id:
            credential = self._credential_by_id(provider, credential_id)
            if credential is None:
                return False
            credential_id = credential.credential_id
        cleared = False
        if model_id:
            tracking_model = self._tracking_model_name(model_id, credential_id)
            health = self._health.get(provider, {}).get(tracking_model)
            if health is not None:
                health.available_after = 0
                health.consecutive_non_ratelimit_failures = 0
                cleared = True
            cleared = (
                self._model_availability.pop(
                    self._availability_key(provider, model_id, credential_id),
                    None,
                )
                is not None
                or cleared
            )
        else:
            prefix = f"{credential_id}:" if credential_id else None
            for health_key, health in self._health.get(provider, {}).items():
                if prefix and not health_key.startswith(prefix):
                    continue
                health.available_after = 0
                health.consecutive_non_ratelimit_failures = 0
                cleared = True
            for key in [
                key
                for key in self._model_availability
                if key[0] == provider
                and (
                    not credential_id
                    or (len(key) == 3 and key[1] == credential_id)
                )
            ]:
                self._model_availability.pop(key, None)
                cleared = True
        if cleared:
            if model_id:
                # Model-scoped clear: reset ONLY the model lane. The provider-
                # lane snapshot (availability/failure_count/cooldown) is durable
                # outage state shared by every model of the lane; wiping it here
                # (R16) meant any per-model clear — the admin endpoint, and
                # _certify_record/probe_provider before EVERY probe, every 6h —
                # erased a legitimate provider-wide quota cooldown, which was
                # then persisted and reloaded fleet-wide. A model-scoped clear
                # under an active provider-lane cooldown therefore leaves the
                # model unroutable until the lane cooldown expires or a
                # provider-wide clear (no model_id) is issued.
                state = self._get_state(provider, model_id, credential_id)
                if state:
                    self._set_state(
                        replace(
                            state,
                            availability_status=AvailabilityStatus.UNKNOWN,
                            failure_kind=None,
                            failure_count=0,
                            cooldown_until=None,
                        )
                    )
            else:
                if not credential_id:
                    self._provider_availability.pop(provider, None)
                # The sweep below misses the credential-AGNOSTIC provider lane
                # when a credential-scoped clear falls back to it via
                # _get_state, so reset it explicitly first.
                provider_state = self._get_state(provider, credential_id=credential_id)
                if provider_state:
                    self._set_state(
                        replace(
                            provider_state,
                            availability_status=AvailabilityStatus.UNKNOWN,
                            failure_kind=None,
                            failure_count=0,
                            cooldown_until=None,
                        )
                    )
                for key, state in list(self._provider_state.items()):
                    if state.provider == provider and (
                        not credential_id or state.credential_id == credential_id
                    ):
                        self._set_state(
                            replace(
                                state,
                                availability_status=AvailabilityStatus.UNKNOWN,
                                failure_kind=None,
                                failure_count=0,
                                cooldown_until=None,
                            )
                        )
        return cleared

    async def clear_capability_mismatch(
        self,
        provider: str,
        model_id: str | None,
        capability: str | None = None,
        credential_id: str | None = None,
    ) -> bool:
        provider = provider.strip()
        model_id = (model_id or "").strip() or None
        if not provider:
            return False
        if credential_id:
            credential = self._credential_by_id(provider, credential_id)
            if credential is None:
                return False
            credential_id = credential.credential_id
        cleared = False
        for key, state in list(self._provider_state.items()):
            if state.provider != provider:
                continue
            if credential_id and state.credential_id != credential_id:
                continue
            if model_id and state.model_id != model_id:
                continue
            if state.availability_status != AvailabilityStatus.CAPABILITY_MISMATCH:
                continue
            if capability and state.failure_kind not in {
                "capability_mismatch",
                f"capability_mismatch:{capability}",
            }:
                continue
            self._set_state(
                replace(
                    state,
                    availability_status=AvailabilityStatus.UNKNOWN,
                    failure_kind=None,
                    failure_count=0,
                    cooldown_until=None,
                )
            )
            if state.model_id:
                self._model_availability.pop(
                    self._availability_key(
                        provider,
                        state.model_id,
                        state.credential_id,
                    ),
                    None,
                )
            cleared = True
        if cleared:
            await self._persist_provider_state()
        return cleared

    def _certification_candidate_scores(
        self,
        *,
        provider: str | None = None,
        credential_id: str | None = None,
        limit: int | None = None,
    ) -> list[CandidateScore]:
        providers = [provider] if provider else list(AI_METRIC_PROVIDERS)
        candidates: list[tuple[float, int, int, str, CandidateScore]] = []
        for provider_index, provider_name in enumerate(providers):
            if not provider_name or not self._is_provider_configured(provider_name):
                continue
            credentials = self._credentials_for_provider(provider_name)
            for credential_index, credential in enumerate(credentials):
                if credential_id and credential.credential_id != credential_id:
                    continue
                provider_state = self._get_state(
                    provider_name,
                    credential_id=credential.credential_id,
                )
                if provider_state and provider_state.manual_disabled_reason:
                    continue
                for record in self._get_records_for_provider(provider_name):
                    if record.disabled_reason:
                        continue
                    if self._require_verified_free and self._record_is_static_hint(record):
                        continue
                    if not self._record_free_policy_allows(record):
                        continue
                    if not self._record_supports_capabilities(record, {"text"}):
                        continue
                    if self._availability_for_record(record, credential.credential_id) in {
                        AvailabilityStatus.AUTH_FAILED,
                        AvailabilityStatus.MANUALLY_DISABLED,
                    }:
                        continue
                    score = self._candidate_score(
                        record,
                        required_capabilities={"text"},
                        preferred_capabilities={"json_schema", "json_object"},
                        credential=credential,
                    )
                    candidates.append(
                        (
                            score.score,
                            provider_index,
                            credential_index,
                            record.routing_key,
                            score,
                        )
                    )
        candidates.sort(key=lambda item: (-item[0], item[1], item[2], item[3]))
        scored = [
            score
            for _score, _provider_index, _credential_index, _route_key, score in candidates
        ]
        return scored[:limit] if limit else scored

    def _certification_candidates(
        self,
        *,
        provider: str | None = None,
        credential_id: str | None = None,
        limit: int | None = None,
    ) -> list[ProviderModelRecord]:
        return [
            candidate.record
            for candidate in self._certification_candidate_scores(
                provider=provider,
                credential_id=credential_id,
                limit=limit,
            )
        ]

    async def certify_provider_models(
        self,
        *,
        provider: str | None = None,
        credential_id: str | None = None,
        full: bool = False,
        limit: int | None = None,
    ) -> dict[str, Any]:
        if not self._provider_probe_enabled:
            return {"status": "disabled", "results": []}
        await self._ensure_registry_loaded(force_cache_reload=True)
        await self._load_provider_state()
        if limit is None:
            limit = (
                settings.AI_CERTIFICATION_FULL_MAX_MODELS
                if full
                else settings.AI_CERTIFICATION_TOP_N_PER_PROVIDER
            )
        results: list[dict[str, Any]] = []
        if provider:
            providers = [provider.strip()]
        else:
            providers = [
                provider_name
                for provider_name in AI_METRIC_PROVIDERS
                if self._is_provider_configured(provider_name)
            ]
        if full and not provider:
            # R16: interleave providers round-robin instead of walking them
            # provider-major. With provider-major consumption the first
            # provider's candidate list (gemini/openrouter list dozens of
            # models, doubled per credential) exhausted the entire global
            # budget before tail providers were ever probed, leaving them
            # uncertified — and unroutable under AI_REQUIRE_VERIFIED_FREE —
            # after every cold bootstrap. Rank-by-rank interleaving certifies
            # every configured provider's top routes first; leftover budget
            # redistributes naturally to providers with deeper catalogs.
            candidate_lists = [
                self._certification_candidate_scores(
                    provider=provider_name,
                    credential_id=credential_id,
                    limit=max(1, limit),
                )
                for provider_name in providers
            ]
            max_rank = max((len(candidates) for candidates in candidate_lists), default=0)
            for rank in range(max_rank):
                for candidates in candidate_lists:
                    if rank >= len(candidates):
                        continue
                    candidate = candidates[rank]
                    results.append(
                        await self._certify_record(
                            candidate.record,
                            credential_id=candidate.credential_id,
                            credential_label=candidate.credential_label,
                        )
                    )
                    if len(results) >= limit:
                        return {"status": "completed", "results": results}
            return {"status": "completed", "results": results}
        for provider_name in providers:
            provider_limit = limit if (provider or full) else settings.AI_CERTIFICATION_TOP_N_PER_PROVIDER
            for candidate in self._certification_candidate_scores(
                provider=provider_name,
                credential_id=credential_id,
                limit=max(1, provider_limit),
            ):
                results.append(
                    await self._certify_record(
                        candidate.record,
                        credential_id=candidate.credential_id,
                        credential_label=candidate.credential_label,
                    )
                )
                if full and len(results) >= limit:
                    return {"status": "completed", "results": results}
        return {"status": "completed", "results": results}

    async def _certify_record(
        self,
        record: ProviderModelRecord,
        *,
        credential_id: str | None = None,
        credential_label: str | None = None,
    ) -> dict[str, Any]:
        self.clear_circuit_breaker(
            provider=record.provider,
            model_id=record.routing_key,
            credential_id=credential_id,
        )
        generation = await self._attempt_generation(
            provider=record.provider,
            model_name=record.routing_key,
            api_model_name=record.model_id,
            contents="Reply with ok.",
            response_schema=None,
            max_retries=1,
            prompt_hash="certification",
            schema_name=None,
            feature_name="provider_certification",
            routing_profile="provider_certification",
            requested_capabilities={"text"},
            fallback_rank=1,
            timeout_seconds=20,
            route_record=record,
            credential_id=credential_id,
            credential_label=credential_label,
        )
        state = self._get_state(
            record.provider,
            record.routing_key,
            credential_id,
        ) or ProviderStateSnapshot(
            provider=record.provider,
            credential_id=credential_id,
            model_id=record.routing_key,
        )
        availability = (
            self._model_availability_status(
                record.provider,
                record.routing_key,
                credential_id,
            )
            or state.availability_status
        )
        status = "ok" if generation is not None else "failed"
        certification_status = (
            CertificationStatus.CERTIFIED
            if generation is not None
            else CertificationStatus.FAILED
        )
        updated_state = replace(
            state,
            availability_status=AvailabilityStatus.AVAILABLE
            if generation is not None
            else availability,
            probe_status=status,
            probe_at=time.time(),
        )
        self._set_state(updated_state)
        self._update_record_runtime_state(
            record.provider,
            record.routing_key,
            availability=AvailabilityStatus.AVAILABLE
            if generation is not None
            else availability,
            success=generation is not None,
        )
        if generation is None and availability in {
            AvailabilityStatus.AUTH_FAILED,
            AvailabilityStatus.QUOTA_EXHAUSTED,
        }:
            try:
                from llm_gateway.engine.model_registry import model_registry

                await model_registry.quarantine_model(
                    record.provider,
                    record.routing_key,
                    reason=availability.value,
                )
            except Exception as exc:
                logger.debug(
                    "model_certification_quarantine_failed",
                    provider=record.provider,
                    model=record.routing_key,
                    error=str(exc),
                )
        await self._persist_provider_state()
        return {
            "provider": record.provider,
            "credential_id": credential_id,
            "credential_label": credential_label,
            "model_id": record.model_id,
            "route_id": record.route_id,
            "route_label": record.route_label,
            "ok": generation is not None,
            "status": availability.value
            if generation is None
            else AvailabilityStatus.AVAILABLE.value,
            "certification_status": certification_status.value,
            "certification_error_kind": None
            if generation is not None
            else availability.value,
        }

    async def probe_provider(
        self,
        provider: str,
        credential_id: str | None = None,
    ) -> dict[str, Any]:
        provider = provider.strip()
        if not self._provider_probe_enabled:
            return {
                "provider": provider,
                "credential_id": credential_id,
                "ok": False,
                "status": "disabled",
            }
        if not self._is_provider_configured(provider):
            return {
                "provider": provider,
                "credential_id": credential_id,
                "ok": False,
                "status": "not_configured",
            }
        await self._ensure_registry_loaded()
        candidates = self._certification_candidate_scores(
            provider=provider,
            credential_id=credential_id,
            limit=1,
        )
        if not candidates:
            return {
                "provider": provider,
                "credential_id": credential_id,
                "ok": False,
                "status": "no_text_models",
            }
        candidate = candidates[0]
        record = candidate.record
        self.clear_circuit_breaker(
            provider=provider,
            model_id=record.routing_key,
            credential_id=candidate.credential_id,
        )
        result = await self._attempt_generation(
            provider=provider,
            model_name=record.routing_key,
            api_model_name=record.model_id,
            contents="Reply with ok.",
            response_schema=None,
            max_retries=1,
            prompt_hash="probe",
            schema_name=None,
            feature_name="provider_probe",
            routing_profile="provider_probe",
            requested_capabilities={"text"},
            fallback_rank=1,
            timeout_seconds=20,
            route_record=record,
            credential_id=candidate.credential_id,
            credential_label=candidate.credential_label,
        )
        state = self._get_state(
            provider,
            record.routing_key,
            candidate.credential_id,
        ) or ProviderStateSnapshot(
            provider=provider,
            credential_id=candidate.credential_id,
            model_id=record.routing_key,
        )
        self._set_state(
            replace(
                state,
                probe_status="ok" if result is not None else "failed",
                probe_at=time.time(),
            )
        )
        await self._persist_provider_state()
        return {
            "provider": provider,
            "credential_id": candidate.credential_id,
            "credential_label": candidate.credential_label,
            "model_id": record.model_id,
            "route_id": record.route_id,
            "ok": result is not None,
            "status": (
                self._model_availability_status(
                    provider,
                    record.routing_key,
                    candidate.credential_id,
                )
                or AvailabilityStatus.UNKNOWN
            ).value,
        }

    async def probe_all_configured_providers(self) -> list[dict[str, Any]]:
        results = []
        for provider in AI_METRIC_PROVIDERS:
            if self._is_provider_configured(provider):
                for credential in self._credentials_for_provider(provider):
                    results.append(
                        await self.probe_provider(
                            provider,
                            credential_id=credential.credential_id,
                        )
                    )
        return results

    # --- Unified generation logic ---

    async def _attempt_generation(
        self,
        *,
        provider: str,
        model_name: str,
        api_model_name: str | None = None,
        contents: str,
        system_instruction: str | None = None,
        response_schema: type | None,
        max_retries: int,
        prompt_hash: str,
        schema_name: str | None,
        feature_name: str | None,
        routing_profile: str | None = None,
        requested_capabilities: set[str] | None = None,
        structured_output_mode: str | None = None,
        max_output_tokens: int | None = None,
        timeout_seconds: float | None = None,
        fallback_rank: int | None = None,
        route_record: ProviderModelRecord | None = None,
        credential_id: str | None = None,
        credential_label: str | None = None,
    ) -> ModelGeneration | None:
        """Attempt generation on a single provider/model. Returns result or None on failure."""
        provider_model_name = api_model_name or model_name
        credential = self._credential_by_id(provider, credential_id)
        if credential is None:
            if credential_id:
                raise AIConfigurationError(f"{provider} credential is not configured")
            credential = ProviderCredential(provider=provider, api_key="")
        effective_credential_id = credential.credential_id
        effective_credential_label = credential_label or credential.credential_label
        tracking_model_name = self._tracking_model_name(model_name, effective_credential_id)
        provider_health = self._health.get(provider, {})
        health = provider_health.get(tracking_model_name)
        if health is None:
            # Model not in health tracking yet (dynamic model); create entry
            health = ModelHealth(name=model_name)
            provider_health[tracking_model_name] = health

        if not health.is_available:
            logger.debug("model_on_cooldown", provider=provider, model=model_name)
            return None

        # Message-role separation: Gemini receives the system instruction natively
        # (via the request config below); providers without a native system role
        # get it folded into the prompt — equivalent to the prior single-prompt
        # behavior, so there is no regression for them.
        if system_instruction and provider != "gemini":
            contents = self._fold_system_instruction(system_instruction, contents)

        retry_count = max(1, max_retries)
        for attempt in range(retry_count):
            started_at = time.perf_counter()
            try:
                if provider == "gemini":
                    client = self._get_credential_client(credential)
                    request_contents, config = self._build_request(
                        model_name=model_name,
                        contents=contents,
                        response_schema=response_schema,
                        structured_output_mode=structured_output_mode,
                        max_output_tokens=max_output_tokens,
                        system_instruction=system_instruction,
                    )
                    # The native genai client carries no request timeout (its
                    # HttpOptions only set api_version), so a hung Gemini socket
                    # would block this coroutine — and the worker thread — forever
                    # while still holding the provider semaphore. Bound it with
                    # the same 90s default the HTTP providers use. asyncio.TimeoutError
                    # (a TimeoutError subclass) is then handled by the generic
                    # transport-failure branch below, which marks the model failed
                    # and falls through to the next candidate.
                    response = await asyncio.wait_for(
                        client.aio.models.generate_content(
                            model=model_name,
                            contents=request_contents,
                            config=config,
                        ),
                        timeout=timeout_seconds or DEFAULT_GEMINI_TIMEOUT_SECONDS,
                    )
                    result = self._parse_response(response, response_schema)
                elif provider == "openrouter":
                    result = await self._generate_openrouter(
                        provider_model_name,
                        contents,
                        response_schema,
                        structured_output_mode=structured_output_mode,
                        max_output_tokens=max_output_tokens,
                        timeout_seconds=timeout_seconds,
                        route_record=route_record,
                        credential=credential,
                    )
                elif provider == "nvidia":
                    result = await self._generate_nvidia(
                        provider_model_name,
                        contents,
                        response_schema,
                        structured_output_mode=structured_output_mode,
                        max_output_tokens=max_output_tokens,
                        timeout_seconds=timeout_seconds,
                        credential=credential,
                    )
                elif provider == "cloudflare":
                    result = await self._generate_cloudflare(
                        provider_model_name,
                        contents,
                        response_schema,
                        structured_output_mode=structured_output_mode,
                        max_output_tokens=max_output_tokens,
                        timeout_seconds=timeout_seconds,
                        credential=credential,
                    )
                elif provider == "mistral":
                    result = await self._generate_mistral(
                        provider_model_name,
                        contents,
                        response_schema,
                        structured_output_mode=structured_output_mode,
                        max_output_tokens=max_output_tokens,
                        timeout_seconds=timeout_seconds,
                        credential=credential,
                    )
                elif provider == "cerebras":
                    result = await self._generate_cerebras(
                        provider_model_name,
                        contents,
                        response_schema,
                        structured_output_mode=structured_output_mode,
                        max_output_tokens=max_output_tokens,
                        timeout_seconds=timeout_seconds,
                        credential=credential,
                    )
                elif provider == "opencodezen":
                    result = await self._generate_opencodezen(
                        provider_model_name,
                        contents,
                        response_schema,
                        structured_output_mode=structured_output_mode,
                        max_output_tokens=max_output_tokens,
                        timeout_seconds=timeout_seconds,
                        credential=credential,
                    )
                elif provider == "groq":
                    result = await self._generate_groq(
                        provider_model_name,
                        contents,
                        response_schema,
                        structured_output_mode=structured_output_mode,
                        max_output_tokens=max_output_tokens,
                        timeout_seconds=timeout_seconds,
                        credential=credential,
                    )
                elif provider == "cohere":
                    result = await self._generate_cohere(
                        provider_model_name,
                        contents,
                        response_schema,
                        structured_output_mode=structured_output_mode,
                        max_output_tokens=max_output_tokens,
                        timeout_seconds=timeout_seconds,
                        credential=credential,
                    )
                elif provider == "github_models":
                    result = await self._generate_github_models(
                        provider_model_name,
                        contents,
                        response_schema,
                        structured_output_mode=structured_output_mode,
                        max_output_tokens=max_output_tokens,
                        timeout_seconds=timeout_seconds,
                        credential=credential,
                    )
                elif provider == "huggingface":
                    result = await self._generate_huggingface(
                        provider_model_name,
                        contents,
                        response_schema,
                        structured_output_mode=structured_output_mode,
                        max_output_tokens=max_output_tokens,
                        timeout_seconds=timeout_seconds,
                        credential=credential,
                    )
                elif provider == "vercel_ai_gateway":
                    result = await self._generate_vercel_ai_gateway(
                        provider_model_name,
                        contents,
                        response_schema,
                        structured_output_mode=structured_output_mode,
                        max_output_tokens=max_output_tokens,
                        timeout_seconds=timeout_seconds,
                        credential=credential,
                    )
                elif provider == "zai":
                    result = await self._generate_zai(
                        provider_model_name,
                        contents,
                        response_schema,
                        structured_output_mode=structured_output_mode,
                        max_output_tokens=max_output_tokens,
                        timeout_seconds=timeout_seconds,
                        credential=credential,
                    )
                elif provider == "llm7":
                    result = await self._generate_llm7(
                        provider_model_name,
                        contents,
                        response_schema,
                        structured_output_mode=structured_output_mode,
                        max_output_tokens=max_output_tokens,
                        timeout_seconds=timeout_seconds,
                        credential=credential,
                    )
                elif provider == "kilocode":
                    result = await self._generate_kilocode(
                        provider_model_name,
                        contents,
                        response_schema,
                        structured_output_mode=structured_output_mode,
                        max_output_tokens=max_output_tokens,
                        timeout_seconds=timeout_seconds,
                        credential=credential,
                    )
                elif provider == "ollama_cloud":
                    result = await self._generate_ollama_cloud(
                        provider_model_name,
                        contents,
                        response_schema,
                        structured_output_mode=structured_output_mode,
                        max_output_tokens=max_output_tokens,
                        timeout_seconds=timeout_seconds,
                        credential=credential,
                    )
                else:
                    return None

                duration_ms = self._duration_ms(started_at)
                self._mark_model_success(
                    provider,
                    model_name,
                    latency_ms=duration_ms,
                    structured_output_mode=structured_output_mode,
                    credential_id=effective_credential_id,
                )
                await self._admission_report_success(provider, effective_credential_id)
                self._schedule_background(
                    self._persist_provider_state(
                        snapshots=[
                            snapshot
                            for key, snapshot in self._provider_state.items()
                            if key[0] == provider
                        ]
                    ),
                    label="persist_provider_state",
                )
                self._schedule_background(
                    self._persist_health_and_metric(
                        provider=provider,
                        model=model_name,
                        credential_id=effective_credential_id,
                        schema_name=schema_name,
                        feature_name=feature_name,
                        routing_profile=routing_profile,
                        requested_capabilities=requested_capabilities,
                        structured_output_mode=structured_output_mode,
                        fallback_rank=fallback_rank,
                        success=True,
                        duration_ms=duration_ms,
                    ),
                    label="persist_health_and_metric",
                )
                logger.info(
                    "ai_generation_success",
                    provider=provider,
                    model=model_name,
                    attempt=attempt + 1,
                    prompt_hash=prompt_hash,
                    schema_name=schema_name,
                    feature_name=feature_name,
                    duration_ms=duration_ms,
                )
                return ModelGeneration(
                    result=result,
                    provider=provider,
                    model=model_name,
                    attempt=attempt + 1,
                    prompt_hash=prompt_hash,
                    schema_name=schema_name,
                    feature_name=feature_name,
                    routing_profile=routing_profile,
                    structured_output_mode=structured_output_mode,
                    fallback_rank=fallback_rank,
                    credential_id=effective_credential_id,
                    credential_label=effective_credential_label,
                    duration_ms=duration_ms,
                )

            except OutputValidationError as e:
                error_str = _sanitize_ai_error(e)
                duration_ms = self._duration_ms(started_at)
                # A model that consistently returns unparseable/invalid JSON for a
                # feature would otherwise keep its high availability score (the
                # schema-mode EWMA only nudges one mode's score) and be selected
                # first on every subsequent request, burning a generation attempt
                # each time. Count consecutive output-validation failures and only
                # cool the model down once it crosses a small threshold, so the
                # within-call structured-mode fallback (e.g. json_schema ->
                # json_object) is preserved on the first failure while a genuinely
                # broken model gets down-ranked for subsequent calls.
                health.consecutive_output_validation_failures += 1
                if (
                    health.consecutive_output_validation_failures
                    >= OUTPUT_VALIDATION_FAILURE_COOLDOWN_THRESHOLD
                ):
                    # _mark_model_failure records the schema-mode failure itself;
                    # recording a standalone sample here too would double-penalize
                    # this mode's EWMA for a single failure.
                    self._mark_model_failure(
                        provider,
                        model_name,
                        error_str,
                        AvailabilityStatus.PROVIDER_ERROR,
                        is_rate_limit=False,
                        backoff_seconds=OUTPUT_VALIDATION_BACKOFF_SECONDS,
                        structured_output_mode=structured_output_mode,
                        requested_capabilities=requested_capabilities,
                        credential_id=effective_credential_id,
                    )
                else:
                    self._record_schema_mode_result(
                        provider,
                        model_name,
                        structured_output_mode,
                        success=False,
                        credential_id=effective_credential_id,
                    )
                self._schedule_background(
                    self._persist_provider_state(
                        snapshots=[
                            snapshot
                            for key, snapshot in self._provider_state.items()
                            if key[0] == provider
                        ]
                    ),
                    label="persist_provider_state",
                )
                self._schedule_background(
                    self._persist_health_and_metric(
                        provider=provider,
                        model=model_name,
                        credential_id=effective_credential_id,
                        schema_name=schema_name,
                        feature_name=feature_name,
                        routing_profile=routing_profile,
                        requested_capabilities=requested_capabilities,
                        structured_output_mode=structured_output_mode,
                        fallback_rank=fallback_rank,
                        failure_kind="output_validation_failure",
                        success=False,
                        duration_ms=duration_ms,
                        error=error_str,
                    ),
                    label="persist_health_and_metric",
                )
                if health.consecutive_non_ratelimit_failures >= self._alert_threshold:
                    await self._maybe_raise_alert(
                        provider=provider,
                        model=model_name,
                        error=error_str,
                        alert_type="repeated_failure",
                    )
                logger.warning(
                    "ai_output_validation_failure",
                    provider=provider,
                    model=model_name,
                    structured_output_mode=structured_output_mode,
                    error=error_str,
                    attempt=attempt + 1,
                )
                break

            except (ClientError, ServerError) as e:
                error_str = _sanitize_ai_error(e)
                availability = self._classify_sdk_failure(error_str)
                is_rate_limit = availability == AvailabilityStatus.RATE_LIMITED
                backoff = self._backoff_seconds_for_failure(availability, error_str)

                self._mark_model_failure(
                    provider,
                    model_name,
                    error_str,
                    availability,
                    is_rate_limit=is_rate_limit,
                    backoff_seconds=backoff,
                    structured_output_mode=structured_output_mode,
                    requested_capabilities=requested_capabilities,
                    credential_id=effective_credential_id,
                )
                await self._admission_report_failure(
                    provider, model_name, availability, backoff, effective_credential_id
                )
                self._schedule_background(
                    self._persist_provider_state(
                        snapshots=[
                            snapshot
                            for key, snapshot in self._provider_state.items()
                            if key[0] == provider
                        ]
                    ),
                    label="persist_provider_state",
                )
                self._schedule_background(
                    self._persist_health_and_metric(
                        provider=provider,
                        model=model_name,
                        credential_id=effective_credential_id,
                        schema_name=schema_name,
                        feature_name=feature_name,
                        routing_profile=routing_profile,
                        requested_capabilities=requested_capabilities,
                        structured_output_mode=structured_output_mode,
                        fallback_rank=fallback_rank,
                        failure_kind=availability.value,
                        success=False,
                        duration_ms=self._duration_ms(started_at),
                        error=error_str,
                    ),
                    label="persist_health_and_metric",
                )

                # Check if alert threshold reached (non-rate-limit failures only)
                if (
                    not is_rate_limit
                    and health.consecutive_non_ratelimit_failures >= self._alert_threshold
                ):
                    await self._maybe_raise_alert(
                        provider=provider,
                        model=model_name,
                        error=error_str,
                        alert_type="repeated_failure",
                    )

                logger.warning(
                    "ai_model_fallback",
                    provider=provider,
                    model=model_name,
                    error=error_str,
                    is_rate_limit=is_rate_limit,
                    attempt=attempt + 1,
                )
                if is_rate_limit or attempt == retry_count - 1:
                    break

            except httpx.HTTPStatusError as e:
                error_text = redact_sensitive_string(e.response.text)
                error_str = f"{e.response.status_code} {error_text}"
                availability = self._classify_http_failure(e.response.status_code, error_text)
                is_rate_limit = availability == AvailabilityStatus.RATE_LIMITED
                backoff = self._backoff_seconds_for_failure(availability, error_str, e.response)

                self._mark_model_failure(
                    provider,
                    model_name,
                    error_str,
                    availability,
                    is_rate_limit=is_rate_limit,
                    backoff_seconds=backoff,
                    structured_output_mode=structured_output_mode,
                    requested_capabilities=requested_capabilities,
                    credential_id=effective_credential_id,
                )
                await self._admission_report_failure(
                    provider, model_name, availability, backoff, effective_credential_id
                )
                self._schedule_background(
                    self._persist_provider_state(
                        snapshots=[
                            snapshot
                            for key, snapshot in self._provider_state.items()
                            if key[0] == provider
                        ]
                    ),
                    label="persist_provider_state",
                )
                self._schedule_background(
                    self._persist_health_and_metric(
                        provider=provider,
                        model=model_name,
                        credential_id=effective_credential_id,
                        schema_name=schema_name,
                        feature_name=feature_name,
                        routing_profile=routing_profile,
                        requested_capabilities=requested_capabilities,
                        structured_output_mode=structured_output_mode,
                        fallback_rank=fallback_rank,
                        failure_kind=availability.value,
                        success=False,
                        duration_ms=self._duration_ms(started_at),
                        error=error_str,
                    ),
                    label="persist_health_and_metric",
                )
                # Off the hot path like every success-path caller (R16): the
                # snapshot's DB round-trips must not serialize the fallback
                # walk against the provider semaphore during an error storm.
                # httpx keeps response.headers/status_code readable after the
                # client closes, and _mark_model_failure above already applied
                # cooldown/availability synchronously.
                self._schedule_background(
                    self._record_provider_quota_snapshot(
                        provider=provider,
                        model=model_name,
                        response=e.response,
                        error=error_str,
                        credential_id=effective_credential_id,
                    ),
                    label="quota_snapshot:http_error",
                )

                # Check if alert threshold reached (non-rate-limit failures only)
                if (
                    not is_rate_limit
                    and health.consecutive_non_ratelimit_failures >= self._alert_threshold
                ):
                    await self._maybe_raise_alert(
                        provider=provider,
                        model=model_name,
                        error=error_str,
                        alert_type="repeated_failure",
                    )

                logger.warning(
                    "ai_model_fallback",
                    provider=provider,
                    model=model_name,
                    error=error_str,
                    is_rate_limit=is_rate_limit,
                    attempt=attempt + 1,
                )
                if is_rate_limit or attempt == retry_count - 1:
                    break

            except Exception as e:
                error_str = _sanitize_ai_error(e)
                availability = self._classify_sdk_failure(error_str)
                is_rate_limit = availability == AvailabilityStatus.RATE_LIMITED
                backoff = self._backoff_seconds_for_failure(availability, error_str)
                self._mark_model_failure(
                    provider,
                    model_name,
                    error_str,
                    availability,
                    is_rate_limit=is_rate_limit,
                    backoff_seconds=backoff,
                    structured_output_mode=structured_output_mode,
                    requested_capabilities=requested_capabilities,
                    credential_id=effective_credential_id,
                )
                await self._admission_report_failure(
                    provider, model_name, availability, backoff, effective_credential_id
                )
                self._schedule_background(
                    self._persist_provider_state(
                        snapshots=[
                            snapshot
                            for key, snapshot in self._provider_state.items()
                            if key[0] == provider
                        ]
                    ),
                    label="persist_provider_state",
                )
                self._schedule_background(
                    self._persist_health_and_metric(
                        provider=provider,
                        model=model_name,
                        credential_id=effective_credential_id,
                        schema_name=schema_name,
                        feature_name=feature_name,
                        routing_profile=routing_profile,
                        requested_capabilities=requested_capabilities,
                        structured_output_mode=structured_output_mode,
                        fallback_rank=fallback_rank,
                        failure_kind=availability.value,
                        success=False,
                        duration_ms=self._duration_ms(started_at),
                        error=error_str,
                    ),
                    label="persist_health_and_metric",
                )

                # Check if alert threshold reached
                if health.consecutive_non_ratelimit_failures >= self._alert_threshold:
                    await self._maybe_raise_alert(
                        provider=provider,
                        model=model_name,
                        error=error_str,
                        alert_type="repeated_failure",
                    )

                is_transport_failure = isinstance(
                    e,
                    (TimeoutError, httpx.TimeoutException, httpx.TransportError),
                )
                log_method = logger.warning if is_transport_failure else logger.error
                log_method(
                    "ai_model_fallback" if is_transport_failure else "ai_unexpected_error",
                    provider=provider,
                    model=model_name,
                    error=error_str,
                    attempt=attempt + 1,
                    is_transport_failure=is_transport_failure,
                )
                if attempt == retry_count - 1:
                    break

        return None

    @staticmethod
    def _structured_modes_for_record(
        record: ProviderModelRecord,
        requested_mode: str | None = None,
    ) -> list[str | None]:
        if requested_mode:
            return [requested_mode]
        if not record.capabilities and not record.native_response_formats:
            return ["json_prompt"]
        modes: list[str] = []
        if "json_schema" in record.native_response_formats or "json_schema" in record.capabilities:
            modes.append("json_schema")
        if (
            "json_object" in record.native_response_formats
            or "json_object" in record.capabilities
            or "json_schema" in modes
        ):
            modes.append("json_object")
        if "json_prompt" in record.capabilities or "json" in record.capabilities:
            modes.append("json_prompt")
        return list(dict.fromkeys(modes or ["json_prompt"]))

    @staticmethod
    def _effective_max_output_tokens(
        *,
        requested_max_output_tokens: int | None,
        record: ProviderModelRecord,
    ) -> int | None:
        if requested_max_output_tokens is not None:
            return requested_max_output_tokens

        try:
            default_cap = int(settings.AI_DEFAULT_MAX_OUTPUT_TOKENS)
        except (TypeError, ValueError):
            default_cap = 2048
        default_cap = max(1, default_cap)

        if record.max_output_tokens:
            try:
                record_cap = int(record.max_output_tokens)
            except (TypeError, ValueError):
                return default_cap
            if record_cap > 0:
                return min(record_cap, default_cap)

        return default_cap

    async def generate(
        self,
        contents: str,
        response_schema: type | None = None,
        max_retries_per_model: int = 1,
        feature_name: str | None = None,
        routing_profile: str | None = None,
        required_capabilities: set[str] | None = None,
        preferred_capabilities: set[str] | None = None,
        max_output_tokens: int | None = None,
        timeout_seconds: float | None = None,
        structured_output_mode: str | None = None,
        system_instruction: str | None = None,
    ) -> object:
        """Generate content using scored catalog-backed model selection."""
        generation = await self.generate_with_metadata(
            contents=contents,
            response_schema=response_schema,
            system_instruction=system_instruction,
            max_retries_per_model=max_retries_per_model,
            feature_name=feature_name,
            routing_profile=routing_profile,
            required_capabilities=required_capabilities,
            preferred_capabilities=preferred_capabilities,
            max_output_tokens=max_output_tokens,
            timeout_seconds=timeout_seconds,
            structured_output_mode=structured_output_mode,
        )
        return generation.result

    async def generate_with_metadata(
        self,
        contents: str,
        response_schema: type | None = None,
        max_retries_per_model: int = 1,
        feature_name: str | None = None,
        routing_profile: str | None = None,
        required_capabilities: set[str] | None = None,
        preferred_capabilities: set[str] | None = None,
        max_output_tokens: int | None = None,
        timeout_seconds: float | None = None,
        structured_output_mode: str | None = None,
        system_instruction: str | None = None,
    ) -> ModelGeneration:
        """Generate content using scored catalog-backed model selection with fallback.

        Builds a candidate list across configured providers, ordered by
        capability fit, certified free status, quality, health, latency, and
        quota signals, then attempts generation on each candidate until one
        succeeds.

        Raises:
            AllModelsExhaustedError: If all models have been tried and failed.
            AIConfigurationError: If no providers are configured or auth fails.
        """
        prompt_hash = hashlib.sha256(contents.encode("utf-8")).hexdigest()[:16]
        schema_name = getattr(response_schema, "__name__", None) if response_schema else None
        feature = feature_name or schema_name or "text_generation"
        profile = routing_profile or ("product_enrichment" if response_schema else "admin_summary")
        profile_defaults = ROUTING_PROFILE_DEFAULTS.get(profile, {})

        # Check that at least one provider is configured
        any_configured = any(
            self._is_provider_configured(provider) for provider in AI_METRIC_PROVIDERS
        )
        if not any_configured:
            raise AIConfigurationError(NO_PROVIDER_KEYS_MESSAGE)

        # Ensure dynamic model registry is loaded (lazy, non-blocking)
        await self._ensure_registry_loaded()

        required = set(
            required_capabilities
            or profile_defaults.get("required")
            or ({"json_prompt"} if response_schema else {"text"})
        )
        preferred = set(preferred_capabilities or profile_defaults.get("preferred") or set())
        if response_schema:
            preferred.add("json_prompt")

        # Build scored candidate list
        candidate_scores = self._build_candidate_scores(
            required_capabilities=required,
            preferred_capabilities=preferred,
        )
        candidates = [(candidate.provider, candidate.model_id) for candidate in candidate_scores]

        if not candidates:
            if await self._provider_inventory_is_warming():
                raise AIInventoryWarmingError(INVENTORY_WARMING_MESSAGE)
            error = PROVIDER_EXHAUSTION_MESSAGE
            await self._maybe_raise_alert(
                provider="all",
                model="*",
                error=error,
                alert_type="all_exhausted",
            )
            raise AllModelsExhaustedError(error)

        # Cap the fallback fan-out so a single enrichment cannot serially walk
        # the entire model x credential x mode x retry matrix under a broad
        # provider outage (latency / cost / quota amplification, worker
        # starvation). Mirrors routing_preview's slice. Honour an optional
        # settings override when present, otherwise use the module default.
        max_candidates = getattr(
            settings, "AI_MAX_FALLBACK_CANDIDATES", DEFAULT_MAX_FALLBACK_CANDIDATES
        )
        try:
            max_candidates = int(max_candidates)
        except (TypeError, ValueError):
            max_candidates = DEFAULT_MAX_FALLBACK_CANDIDATES
        max_candidates = max(1, max_candidates)
        bounded_candidates = candidate_scores[:max_candidates]

        # Read-before-dispatch (shared mode): a single batched Redis round-trip
        # drops every candidate whose (provider[:credential]) lane is already
        # tripped or on cooldown, so a 429/outage another replica observed is
        # honored BEFORE the walk begins rather than rediscovered per-candidate.
        #
        # Breaker/cooldown state is consulted ONCE per walk (batched, here). A cooldown
        # written mid-walk by an earlier candidate does NOT re-filter later same-lane
        # candidates within this walk — accepted residual (plan-owner sign-off, P1.6
        # review): parity with local mode's per-model cooldowns, walk is capped, and
        # the shared rate bucket remains the per-request cross-replica floor.
        if settings.AI_ADMISSION_MODE == "shared" and bounded_candidates:
            blocked_lanes = await self._admission.blocked(
                list(
                    dict.fromkeys(
                        self._admission_lane(candidate.provider, candidate.credential_id)
                        for candidate in bounded_candidates
                    )
                )
            )
            if blocked_lanes:
                bounded_candidates = [
                    candidate
                    for candidate in bounded_candidates
                    if self._admission_lane(candidate.provider, candidate.credential_id)
                    not in blocked_lanes
                ]

        last_error: Exception | None = None
        for fallback_rank, candidate in enumerate(bounded_candidates, start=1):
            provider = candidate.provider
            model_name = candidate.record.routing_key
            api_model_name = candidate.record.model_id
            modes: list[str | None] = [None]
            if response_schema:
                modes = self._structured_modes_for_record(
                    candidate.record,
                    requested_mode=structured_output_mode,
                )
            for mode in modes:
                effective_max_output_tokens = self._effective_max_output_tokens(
                    requested_max_output_tokens=max_output_tokens,
                    record=candidate.record,
                )
                # Dispatch guard: acquire a per-provider admission permit before
                # dispatch. Shared mode uses the distributed rate bucket +
                # concurrency lease; local mode uses the process-local
                # per-provider concurrency clamp (the retired semaphore's
                # replacement). A denial is treated exactly like an on-cooldown
                # candidate — record the reason and skip to the next candidate
                # (the remaining modes share this lane and would be denied
                # identically).
                if settings.AI_ADMISSION_MODE == "shared":
                    admission = await self._admission.admit(provider, candidate.credential_id)
                else:
                    admission = await self._local_admission.admit(
                        provider, candidate.credential_id
                    )
                if not admission.allowed:
                    last_error = RuntimeError(
                        f"{provider}:{model_name}: admission denied ({admission.reason})"
                    )
                    break
                dispatch_slot = self._admission_slot(admission)
                try:
                    async with dispatch_slot:
                        result = await self._attempt_generation(
                            provider=provider,
                            model_name=model_name,
                            api_model_name=api_model_name,
                            contents=contents,
                            system_instruction=system_instruction,
                            response_schema=response_schema,
                            max_retries=max_retries_per_model,
                            prompt_hash=prompt_hash,
                            schema_name=schema_name,
                            feature_name=feature,
                            routing_profile=profile,
                            requested_capabilities=required,
                            structured_output_mode=mode,
                            max_output_tokens=effective_max_output_tokens,
                            timeout_seconds=timeout_seconds,
                            fallback_rank=fallback_rank,
                            route_record=candidate.record,
                            credential_id=candidate.credential_id,
                            credential_label=candidate.credential_label,
                        )
                    if result is not None:
                        return result
                    failure_error = self._last_recorded_candidate_error(
                        provider,
                        model_name,
                        credential_id=candidate.credential_id,
                    )
                    if failure_error is not None:
                        last_error = failure_error
                except AIConfigurationError as e:
                    last_error = e
                    continue
                except Exception as e:
                    last_error = e
                    continue

        # All models exhausted — raise alert
        await self._maybe_raise_alert(
            provider="all",
            model="*",
            error=_sanitize_ai_error(last_error) if last_error else "All models failed",
            alert_type="all_exhausted",
        )

        attempted = len(bounded_candidates)
        suffix = (
            f" (capped from {len(candidates)} candidates)"
            if attempted < len(candidates)
            else ""
        )
        raise AllModelsExhaustedError(
            f"All {attempted} models exhausted{suffix}. "
            f"Last error: {_sanitize_ai_error(last_error)}"
        )

    def _last_recorded_candidate_error(
        self,
        provider: str,
        model_name: str,
        credential_id: str | None = None,
    ) -> Exception | None:
        health = self._health.get(provider, {}).get(
            self._tracking_model_name(model_name, credential_id)
        )
        if health and health.last_error:
            return RuntimeError(f"{provider}:{model_name}: {health.last_error}")
        state = self._get_state(provider, model_name, credential_id)
        if state and state.failure_kind:
            return RuntimeError(f"{provider}:{model_name}: {state.failure_kind}")
        availability = self._model_availability_status(provider, model_name, credential_id)
        if availability and availability != AvailabilityStatus.UNKNOWN:
            return RuntimeError(f"{provider}:{model_name}: {availability.value}")
        return None

    async def can_generate(
        self,
        *,
        required_capabilities: set[str] | None = None,
        preferred_capabilities: set[str] | None = None,
        routing_profile: str | None = None,
    ) -> bool:
        """Return whether any configured provider can satisfy the current policy."""
        try:
            await self._ensure_registry_loaded()
        except Exception as exc:
            logger.debug("ai_can_generate_registry_load_failed", error=str(exc))
        profile_defaults = ROUTING_PROFILE_DEFAULTS.get(routing_profile or "", {})
        required = set(required_capabilities or profile_defaults.get("required") or set())
        preferred = set(preferred_capabilities or profile_defaults.get("preferred") or set())
        return bool(
            self._build_candidate_list(
                required_capabilities=required,
                preferred_capabilities=preferred,
            )
        )

    def _provider_inventory_sort_key(
        self, record: ProviderModelRecord
    ) -> tuple[int, int, int, int, int, float, int, str]:
        routable = self._is_record_routable_for_any_credential(
            record, required_capabilities={"text"}
        )
        supports_text = self._record_supports_capabilities(record, {"text"})
        free_rank = {
            FreeStatus.EXPLICIT_FREE: 0,
            FreeStatus.ACCOUNT_QUOTA_FREE: 1,
            FreeStatus.PLAN_ALLOWLIST_FREE: 1,
            FreeStatus.UNKNOWN: 2,
        }.get(record.free_status, 3)
        certification_rank = {
            CertificationStatus.CERTIFIED: 0,
            CertificationStatus.UNCERTIFIED: 1,
            CertificationStatus.FAILED: 2,
            CertificationStatus.UNKNOWN: 3,
        }.get(self._best_effective_certification_status(record), 4)
        availability_rank = {
            AvailabilityStatus.AVAILABLE: 0,
            AvailabilityStatus.UNKNOWN: 1,
            AvailabilityStatus.RATE_LIMITED: 2,
            AvailabilityStatus.QUOTA_EXHAUSTED: 3,
            AvailabilityStatus.PROVIDER_ERROR: 4,
            AvailabilityStatus.AUTH_FAILED: 5,
            AvailabilityStatus.MANUALLY_DISABLED: 6,
            AvailabilityStatus.CAPABILITY_MISMATCH: 7,
        }.get(self._availability_for_record(record), 8)
        quality_score = float(record.quality_score or 0.0)
        context_window = int(record.context_window or 0)
        return (
            0 if routable else 1,
            0 if supports_text else 1,
            free_rank,
            certification_rank,
            availability_rank,
            -quality_score,
            -context_window,
            record.routing_key,
        )

    async def get_provider_inventory(self, redis_client: Any | None = None) -> dict[str, Any]:
        """Return admin-safe provider inventory and routing policy status."""
        try:
            await self._ensure_registry_loaded(force_cache_reload=True)
            await self._load_provider_state(redis_client)
        except Exception as exc:
            logger.debug("provider_inventory_registry_load_failed", error=str(exc))

        # Quota lanes are read hash-first (fresh, field-atomic writes from
        # every worker), falling back to the per-field durable keys only when
        # Redis is empty/unavailable (flush/restart recovery). The legacy
        # whole-aggregate RuntimeState row is gone (R16): its read-modify-write
        # under a process-local lock lost concurrent workers' lanes, and the
        # warm-back hset loop here overwrote newer field-atomic hash entries
        # with stale aggregate data.
        quota_by_provider: dict[str, Any] = {}
        if redis_client is not None:
            try:
                raw = await redis_client.hgetall(AI_PROVIDER_QUOTA_REDIS_KEY)
                for key, value in (raw or {}).items():
                    if isinstance(key, bytes):
                        key = key.decode("utf-8")
                    if isinstance(value, bytes):
                        value = value.decode("utf-8")
                    try:
                        quota_by_provider[str(key)] = json.loads(value)
                    except (TypeError, ValueError, json.JSONDecodeError):
                        continue
            except Exception as exc:
                logger.debug("provider_inventory_quota_read_failed", error=str(exc))
        if not quota_by_provider:
            for provider_name in AI_METRIC_PROVIDERS:
                credentials = self._credentials_for_provider(provider_name)
                if not credentials:
                    continue
                quota_fields = {
                    self._quota_field(provider_name, credential.credential_id)
                    for credential in credentials
                }
                # Single-key lanes (and rows recorded before a provider gained
                # extra keys) live under the credential-agnostic field.
                quota_fields.add(self._quota_field(provider_name))
                for quota_field in sorted(quota_fields):
                    try:
                        snapshot = await get_runtime_state(
                            f"{AI_PROVIDER_QUOTA_REDIS_KEY}:{quota_field}"
                        )
                    except Exception:
                        continue
                    if isinstance(snapshot, dict):
                        quota_by_provider[quota_field] = snapshot

        providers = []
        provider_fetch_errors: dict[str, dict[str, Any]] = {}
        quarantined_models: list[dict[str, Any]] = []
        try:
            from llm_gateway.engine.model_registry import model_registry

            provider_fetch_errors = model_registry.provider_fetch_errors()
            quarantined_models = sorted(
                [
                    {
                        "provider": payload.get("provider"),
                        "model_id": payload.get("model_id"),
                        "reason": payload.get("reason"),
                        "quarantined_at": payload.get("quarantined_at"),
                    }
                    for payload in model_registry.quarantine_snapshot().values()
                    if payload.get("provider") and payload.get("model_id")
                ],
                key=lambda item: (str(item["provider"]), str(item["model_id"])),
            )
        except Exception:
            provider_fetch_errors = {}
            quarantined_models = []
        for provider in AI_METRIC_PROVIDERS:
            records = self._get_records_for_provider(provider)
            credentials = self._credentials_for_provider(provider)
            configured = bool(credentials)
            provider_state = self._get_state(provider)
            counts = Counter(record.free_status.value for record in records)
            availability_counts = Counter(
                min(
                    (
                        self._availability_for_record(
                            record,
                            credential.credential_id,
                        )
                        for credential in credentials
                    ),
                    key=lambda status: status.value,
                    default=self._availability_for_record(record),
                ).value
                for record in records
            )
            routable = [
                record
                for record in records
                if any(
                    self._is_record_routable(
                        record,
                        required_capabilities={"text"},
                        credential_id=credential.credential_id,
                    )
                    for credential in credentials
                )
            ]
            capability_counts = {
                capability: sum(
                    1
                    for record in records
                    if self._record_supports_capabilities(record, {capability})
                )
                for capability in (
                    "text",
                    "json_prompt",
                    "json_object",
                    "json_schema",
                    "tool_calling",
                    "vision_input",
                    "streaming",
                )
            }
            routing_profile_counts = {
                profile: sum(
                    1
                    for record in records
                    if any(
                        self._is_record_routable(
                            record,
                            required_capabilities=defaults.get("required") or {"text"},
                            credential_id=credential.credential_id,
                        )
                        for credential in credentials
                    )
                )
                for profile, defaults in ROUTING_PROFILE_DEFAULTS.items()
            }
            blocked_reasons = Counter()
            for record in records:
                if record in routable:
                    continue
                if record.disabled_reason:
                    blocked_reasons[record.disabled_reason] += 1
                elif provider in self._manual_disabled_providers:
                    blocked_reasons["manually_disabled"] += 1
                elif not configured:
                    blocked_reasons["not_configured"] += 1
                elif not self._record_supports_capabilities(record, {"text"}):
                    blocked_reasons["capability_mismatch"] += 1
                elif self._free_routing_enabled and not (
                    self._record_is_certified_free(record)
                    or any(
                        self._record_is_certified_free(record, credential.credential_id)
                        for credential in credentials
                    )
                ):
                    blocked_reasons["uncertified"] += 1
                elif self._availability_for_record(record) != AvailabilityStatus.UNKNOWN:
                    blocked_reasons[self._availability_for_record(record).value] += 1
                else:
                    blocked_reasons["policy"] += 1
            provider_quota = quota_by_provider.get(provider)
            if provider_state and provider_state.quota_headers:
                provider_quota = {
                    **(provider_quota or {}),
                    "headers": self._admin_quota_headers(provider_state.quota_headers),
                }
            credential_lanes = [
                self._credential_inventory_payload(credential, quota_by_provider)
                for credential in credentials
            ]
            providers.append(
                {
                    "provider": provider,
                    "configured": configured,
                    "credentials": credential_lanes,
                    "credential_count": len(credentials),
                    "availability_status": (
                        provider_state.availability_status
                        if provider_state
                        else self._provider_availability.get(
                            provider,
                            AvailabilityStatus.UNKNOWN,
                        )
                    ).value,
                    "disabled_reason": (
                        provider_state.manual_disabled_reason
                        if provider_state
                        else self._manual_disabled_providers.get(provider)
                    ),
                    "state_source": "redis" if provider_state else "process",
                    "failure_kind": provider_state.failure_kind if provider_state else None,
                    "failure_count": provider_state.failure_count if provider_state else 0,
                    "cooldown_until": provider_state.cooldown_until if provider_state else None,
                    "last_success_at": provider_state.last_success_at if provider_state else None,
                    "last_failure_at": provider_state.last_failure_at if provider_state else None,
                    "latency_ewma_ms": provider_state.latency_ewma_ms if provider_state else None,
                    "success_ewma": provider_state.success_ewma if provider_state else None,
                    "probe_status": provider_state.probe_status if provider_state else None,
                    "probe_at": provider_state.probe_at if provider_state else None,
                    "fetch_error": provider_fetch_errors.get(provider),
                    "total_models": len(records),
                    "routable_models": len(routable),
                    "free_status_counts": dict(counts),
                    "availability_status_counts": dict(availability_counts),
                    "routable_model_count_by_capability": capability_counts,
                    "routing_profile_counts": routing_profile_counts,
                    "top_blocked_reason": (
                        blocked_reasons.most_common(1)[0][0] if blocked_reasons else None
                    ),
                    "quota": provider_quota,
                    "models": [
                        {
                            "model_id": record.model_id,
                            "route_id": record.route_id,
                            "route_label": record.route_label,
                            "display_name": record.display_name,
                            "capabilities": sorted(record.capabilities),
                            "input_modalities": sorted(record.input_modalities),
                            "output_modalities": sorted(record.output_modalities),
                            "native_response_formats": sorted(record.native_response_formats),
                            "context_window": record.context_window,
                            "max_output_tokens": record.max_output_tokens,
                            "supports_streaming": record.supports_streaming,
                            "supports_tools": record.supports_tools,
                            "free_status": record.free_status.value,
                            "free_reason": record.free_reason,
                            "quality_score": record.quality_score,
                            "quality_source": record.quality_source,
                            "quality_updated_at": record.quality_updated_at,
                            "certification_status": self._effective_certification_status(
                                record
                            ).value,
                            "certified_at": self._effective_certified_at(record),
                            "certification_error_kind": (
                                self._effective_certification_error_kind(record)
                            ),
                            "credential_states": [
                                self._record_credential_inventory_payload(
                                    record,
                                    credential,
                                )
                                for credential in credentials
                            ],
                            "availability_status": self._availability_for_record(record).value,
                            "state_source": "redis"
                            if (record_state := self._record_state(record))
                            else "process",
                            "failure_kind": (
                                record_state.failure_kind
                                if record_state
                                else record.last_failure_kind
                            ),
                            "failure_count": (
                                record_state.failure_count
                                if record_state
                                else 0
                            ),
                            "cooldown_until": (
                                record_state.cooldown_until
                                if record_state
                                else None
                            ),
                            "last_success_at": (
                                record_state.last_success_at
                                if record_state
                                else record.last_success_at
                            ),
                            "last_failure_at": (
                                record_state.last_failure_at
                                if record_state
                                else record.last_failure_at
                            ),
                            "last_failure_kind": (
                                record_state.failure_kind
                                if record_state
                                else record.last_failure_kind
                            ),
                            "latency_ewma_ms": (
                                record_state.latency_ewma_ms
                                if record_state
                                else None
                            ),
                            "success_ewma": (
                                record_state.success_ewma
                                if record_state
                                else None
                            ),
                            "quota_headers": (
                                self._admin_quota_headers(record_state.quota_headers)
                                if record_state
                                else {}
                            ),
                            "probe_status": (
                                record_state.probe_status
                                if record_state
                                else None
                            ),
                            "probe_at": (
                                record_state.probe_at
                                if record_state
                                else None
                            ),
                            "schema_mode_success_ewma": (
                                record_state.schema_mode_success_ewma
                                if record_state
                                else {}
                            ),
                            "source": record.source,
                            "rate_limit_tier": record.rate_limit_tier,
                            "disabled_reason": record.disabled_reason,
                            "circuit_breaker_expires_at": (
                                self._health.get(provider, {})
                                .get(record.routing_key, ModelHealth(record.routing_key))
                                .available_after
                                or None
                            ),
                            "routable": record in routable,
                        }
                        for record in sorted(
                            records, key=self._provider_inventory_sort_key
                        )
                    ],
                }
            )

        registry_records = sum(provider["total_models"] for provider in providers)
        configured_provider_count = sum(1 for provider in providers if provider["configured"])
        try:
            routable_candidates = len(
                self._build_candidate_scores(required_capabilities={"text"})
            )
        except Exception as exc:
            logger.debug("provider_inventory_routable_count_failed", error=str(exc))
            routable_candidates = 0
        try:
            from llm_gateway.engine import inventory_readiness

            bootstrap_status = await inventory_readiness.get_ai_inventory_bootstrap_status()
            readiness = inventory_readiness.build_ai_provider_inventory_readiness(
                registry_enabled=settings.AI_MODEL_REGISTRY_ENABLED,
                configured_provider_count=configured_provider_count,
                registry_records=registry_records,
                routable_candidates=routable_candidates,
                bootstrap_status=bootstrap_status,
            )
        except Exception as exc:
            logger.debug("provider_inventory_readiness_failed", error=str(exc))
            readiness = {
                "state": "ready" if routable_candidates else "empty",
                "message": (
                    "AI provider inventory is ready."
                    if routable_candidates
                    else "AI provider inventory is empty."
                ),
                "registry_records": registry_records,
                "routable_candidates": routable_candidates,
                "bootstrap_task_id": None,
                "bootstrap_started_at": None,
                "bootstrap_completed_at": None,
                "bootstrap_error": None,
            }

        try:
            from llm_gateway.engine.model_registry import model_registry

            last_refresh_at = model_registry.last_refresh_at
        except Exception:
            last_refresh_at = None
        return {
            "providers": providers,
            "last_refresh_at": last_refresh_at,
            "free_routing_enabled": self._free_routing_enabled,
            "allowed_free_statuses": sorted(self._allowed_free_statuses),
            "account_quota_providers": sorted(self._account_quota_providers),
            "include_account_quota_providers": self._include_account_quota_providers,
            "include_developer_tier_providers": self._include_developer_tier_providers,
            "require_verified_free": self._require_verified_free,
            "provider_fetch_errors": provider_fetch_errors,
            "quarantined_models": quarantined_models,
            "readiness": readiness,
        }

    async def warmup_models(self) -> dict[str, bool]:
        """Trigger parallel dummy pings to routable catalog models to eliminate cold starts."""
        await self._ensure_registry_loaded()
        results = {}

        async def ping(record: ProviderModelRecord) -> None:
            provider = record.provider
            model_name = record.routing_key
            try:
                result = await self._attempt_generation(
                    provider=provider,
                    model_name=model_name,
                    api_model_name=record.model_id,
                    contents="hi",
                    response_schema=None,
                    max_retries=1,
                    prompt_hash="warmup",
                    schema_name=None,
                    feature_name="model_warmup",
                    routing_profile="model_warmup",
                    requested_capabilities={"text"},
                    fallback_rank=1,
                    timeout_seconds=20,
                    route_record=record,
                )
                results[f"{provider}:{model_name}"] = result is not None
            except Exception as e:
                logger.debug("model_warmup_failed", model=f"{provider}:{model_name}", error=str(e))
                results[f"{provider}:{model_name}"] = False

        tasks = []
        for provider in AI_METRIC_PROVIDERS:
            if not self._is_provider_configured(provider):
                continue
            records = [
                record
                for record in self._get_records_for_provider(provider)
                if self._is_record_routable_for_any_credential(
                    record, required_capabilities={"text"}
                )
            ]
            if records:
                tasks.append(ping(records[0]))

        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

        return results


# Singleton instance
model_pool = ModelPool()
