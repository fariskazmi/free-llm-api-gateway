"""Explicit configuration surface of the llm-gateway.

Field definitions are copied verbatim from src.core.config.Settings; the
parity test (tests/llm_gateway/test_settings_parity.py) fails on any drift.
When the gateway becomes a standalone service (P1) this file IS its config.
"""

from __future__ import annotations

from urllib.parse import quote, urlsplit, urlunsplit

from pydantic import field_validator
from pydantic_settings import BaseSettings

# Duplicated in src/core/config.py -- keep in sync; the function
# (is_placeholder_secret) is single-sourced, this set is not.
PLACEHOLDER_VALUES = {"", "changeme", "change-me", "example", "your-gemini-api-key-here"}

# Canonical environments and their accepted aliases. Copied verbatim from
# src.core.config so the standalone gateway normalizes ENVIRONMENT to the same
# canonical value the host app does (the parity test guards against drift).
_ENVIRONMENT_ALIASES = {
    "production": "production",
    "prod": "production",
    "staging": "staging",
    "stage": "staging",
    "development": "development",
    "develop": "development",
    "dev": "development",
    "local": "development",
    "test": "test",
    "testing": "test",
    "ci": "test",
}


def is_placeholder_secret(value: str | None) -> bool:
    """Moved verbatim from src.core.config._is_placeholder_secret."""
    normalized = (value or "").strip().lower()
    return (
        normalized in PLACEHOLDER_VALUES
        or normalized.startswith("replace-with-")
        # Also catch the "change-this-/change-me/changeme" family so a shipped
        # example secret (e.g. change-this-redis-password) can't boot production.
        or normalized.startswith("change-this-")
        or normalized.startswith("change-me")
        or normalized == "changeme"
    )


class GatewaySettings(BaseSettings):
    """Every setting the router engine reads. Same env vars as the host app."""

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8", "extra": "ignore"}

    # --- App (P1 standalone service) ---
    # ENVIRONMENT + its normalizer are copied verbatim from src.core.config so
    # the gateway resolves the same canonical value the host app does (parity
    # test guards it). It has an app counterpart, so it is NOT gateway-only.
    ENVIRONMENT: str = "development"
    # P2.4: gates the gateway's own GET /metrics (service/app.py). Has an app
    # counterpart (src/core/config.py), so it is NOT gateway-only (see
    # GATEWAY_ONLY_FIELDS in tests/llm_gateway/test_settings_parity.py).
    METRICS_TOKEN: str = ""
    # Standalone-service logging level (read by infra/logging.setup_logging).
    LOG_LEVEL: str = "INFO"

    # --- Infra (used by provider_state / P1 service) ---
    DATABASE_URL: str = "postgresql+asyncpg://mgp_user:changeme@postgres:5432/motorcyclegearpicker"
    DATABASE_URL_SYNC: str = "postgresql://mgp_user:changeme@postgres:5432/motorcyclegearpicker"
    REDIS_URL: str = "redis://redis:6379/0"
    REDIS_PASSWORD: str = ""
    REDIS_MAX_CONNECTIONS: int = 50
    REDIS_SOCKET_TIMEOUT_SECONDS: float = 2.0
    APP_REDIS_URL: str = ""
    DURABLE_STATE_ENABLED: bool = True

    # --- DB connection pool sizing (read by infra/db.database_engine_options) ---
    # Copied from src.core.config.Settings (verbatim defaults) so the standalone
    # service pools identically to the host app's web/worker engines.
    WEB_DB_POOL_SIZE: int = 10
    WEB_DB_MAX_OVERFLOW: int = 20
    WORKER_DB_POOL_SIZE: int = 5
    WORKER_DB_MAX_OVERFLOW: int = 5

    # --- Provider credentials & base URLs (config.py:127-163, verbatim) ---
    GEMINI_API_KEY: str = ""
    OPENROUTER_API_KEY: str = ""
    OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1"
    OPENROUTER_SITE_URL: str = "http://localhost:3000"
    OPENROUTER_APP_NAME: str = "MotorcycleGearPicker"
    NVIDIA_API_KEY: str = ""
    NVIDIA_BASE_URL: str = "https://integrate.api.nvidia.com/v1"
    CLOUDFLARE_ACCOUNT_ID: str = ""
    CLOUDFLARE_API_KEY: str = ""
    CLOUDFLARE_BASE_URL: str = "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run"
    MISTRAL_API_KEY: str = ""
    MISTRAL_BASE_URL: str = "https://api.mistral.ai/v1"
    CEREBRAS_API_KEY: str = ""
    CEREBRAS_BASE_URL: str = "https://api.cerebras.ai/v1"
    OPENCODEZEN_API_KEY: str = ""
    OPENCODEZEN_BASE_URL: str = "https://opencode.ai/zen/v1"
    GROQ_API_KEY: str = ""
    GROQ_BASE_URL: str = "https://api.groq.com/openai/v1"
    COHERE_API_KEY: str = ""
    COHERE_BASE_URL: str = "https://api.cohere.com/v2"
    GITHUB_MODELS_TOKEN: str = ""
    GITHUB_MODELS_BASE_URL: str = "https://models.github.ai"
    GITHUB_MODELS_ORG: str = ""
    HUGGINGFACE_TOKEN: str = ""
    HUGGINGFACE_BASE_URL: str = "https://router.huggingface.co/v1"
    AI_GATEWAY_API_KEY: str = ""
    VERCEL_AI_GATEWAY_API_KEY: str = ""
    VERCEL_AI_GATEWAY_BASE_URL: str = "https://ai-gateway.vercel.sh/v1"
    ZAI_API_KEY: str = ""
    ZAI_BASE_URL: str = "https://open.bigmodel.cn/api/paas/v4"
    LLM7_API_KEY: str = ""
    LLM7_BASE_URL: str = "https://api.llm7.io/v1"
    KILOCODE_API_KEY: str = ""
    KILO_API_KEY: str = ""
    KILOCODE_BASE_URL: str = "https://api.kilo.ai/api/gateway"
    OLLAMA_API_KEY: str = ""
    OLLAMA_CLOUD_BASE_URL: str = "https://ollama.com/api"

    # --- AI Selection & Registry (config.py:165-198, verbatim) ---
    AI_MODEL_REGISTRY_ENABLED: bool = True
    AI_MODEL_REGISTRY_REFRESH_HOURS: int = 24
    ARTIFICIAL_ANALYSIS_API_KEY: str = ""
    AI_QUALITY_REFRESH_HOURS: int = 24
    AI_CERTIFICATION_TOP_N_PER_PROVIDER: int = 3
    AI_CERTIFICATION_FULL_MAX_MODELS: int = 50
    AI_REQUIRE_VERIFIED_FREE: bool = True
    AI_FREE_ROUTING_ENABLED: bool = True
    AI_ALLOWED_FREE_STATUSES: str = "explicit_free,plan_allowlist_free"
    AI_ACCOUNT_QUOTA_PROVIDERS: str = "gemini,vercel_ai_gateway,llm7,ollama_cloud"
    AI_PROVIDER_CIRCUIT_BREAKER_MINUTES: int = 30
    AI_PROVIDER_FAILURE_THRESHOLD: int = 3
    AI_PROVIDER_PROBE_ENABLED: bool = True
    AI_PROVIDER_CONCURRENCY_DEFAULT: int = 2
    AI_PROVIDER_CONCURRENCY_LIMITS: str = (
        "gemini=2,openrouter=2,nvidia=2,cloudflare=1,mistral=1,cerebras=1,"
        "opencodezen=1,groq=1,cohere=1,github_models=1,huggingface=1,"
        "vercel_ai_gateway=1,zai=1,llm7=1,kilocode=1,ollama_cloud=2"
    )
    AI_HUGGINGFACE_MODEL_SUFFIX: str = ":cheapest"
    AI_HUGGINGFACE_ROUTED_PROVIDER_ALLOWLIST: str = "hf-inference,cerebras,groq"
    AI_INCLUDE_DEVELOPER_TIER_PROVIDERS: bool = True
    AI_INCLUDE_ACCOUNT_QUOTA_PROVIDERS: bool = True
    AI_ALERT_FAILURE_THRESHOLD: int = 5
    AI_ENDPOINT_RATE_LIMIT_MAX_REQUESTS: int = 20
    AI_ENDPOINT_RATE_LIMIT_WINDOW_SECONDS: int = 3600
    AI_DEFAULT_MAX_OUTPUT_TOKENS: int = 2048
    AI_MAX_FALLBACK_CANDIDATES: int = 12
    AI_ENABLED_PROVIDERS: str = (
        "gemini,openrouter,nvidia,cloudflare,mistral,cerebras,opencodezen,"
        "groq,cohere,github_models,huggingface,vercel_ai_gateway,zai,llm7,"
        "kilocode,ollama_cloud"
    )

    # --- Admission control (P1) ---
    # Gateway-native: no src.core.config.Settings counterpart yet (see
    # GATEWAY_ONLY_FIELDS in tests/llm_gateway/test_settings_parity.py).
    # Default flipped to "shared" in P1.12 after gates G1+G2 passed (see
    # backend/scripts/llm_spike/SPIKE_RESULTS.md): the app workers now share
    # distributed admission state on the app Redis. "local" remains the rollback
    # / single-node escape hatch (in-process per-provider concurrency caps only,
    # no cross-replica rate limiting). The test suite pins "local" via
    # tests/conftest.py so it stays hermetic against an AsyncMock Redis.
    AI_ADMISSION_MODE: str = "shared"  # shared | local
    AI_RATE_LIMIT_SAFETY_FACTOR: float = 0.8  # consume at most 80% of published limits
    AI_PROVIDER_RATE_LIMITS: str = (
        # provider=RPM/RPD, conservative floors; per-deploy overrides via env.
        # Published free-tier numbers drift — verify each against provider docs
        # at deploy time and bump here; the safety factor absorbs small drift.
        "gemini=8/200,openrouter=15/150,nvidia=30/1000,cloudflare=20/1000,"
        "mistral=30/500,cerebras=25/900,opencodezen=10/500,groq=25/900,"
        "cohere=15/900,github_models=10/150,huggingface=25/500,"
        "vercel_ai_gateway=10/500,zai=10/500,llm7=10/500,kilocode=10/500,"
        "ollama_cloud=15/500"
    )
    AI_RATE_LIMIT_DEFAULT_RPM: int = 6
    AI_RATE_LIMIT_DEFAULT_RPD: int = 200

    # --- Gateway service/client (P1.8) ---
    # Gateway-native: no src.core.config.Settings counterpart, so these are
    # allowlisted in tests/llm_gateway/test_settings_parity.py::GATEWAY_ONLY_FIELDS.
    LLM_GATEWAY_AUTH_TOKEN: str = ""  # shared secret between the SDK client and service
    LLM_GATEWAY_URL: str = ""  # client-side: base URL of the gateway service
    LLM_GATEWAY_CONTROL_LOCK_TTL_SECONDS: int = 300  # control-plane leader-lock TTL

    @field_validator("ENVIRONMENT", mode="before")
    @classmethod
    def _normalize_environment(cls, value: object) -> str:
        # Copied verbatim from src.core.config.Settings._normalize_environment.
        normalized = str(value if value is not None else "").strip().lower()
        if not normalized:
            return "development"
        canonical = _ENVIRONMENT_ALIASES.get(normalized)
        if canonical is None:
            allowed = sorted(set(_ENVIRONMENT_ALIASES.values()))
            raise ValueError(
                f"ENVIRONMENT must be one of {allowed} or a known alias; got {value!r}"
            )
        return canonical

    # --- Derived properties (copied verbatim from src.core.config.Settings) ---

    @property
    def is_production(self) -> bool:
        # Copied verbatim from src.core.config.Settings.is_production. Read by
        # infra/logging.setup_logging to pick JSON vs console rendering.
        return self.ENVIRONMENT == "production"

    @property
    def app_redis_url(self) -> str:
        return self.APP_REDIS_URL.strip() or self._with_redis_password(self.REDIS_URL)

    def _with_redis_password(self, url: str) -> str:
        # MOVED VERBATIM from src.core.config.Settings._with_redis_password.
        # app_redis_url depends on it, so it travels with that property even
        # though it is not itself one of the six named derived properties.
        password = self.REDIS_PASSWORD.strip()
        if not password:
            return url
        parts = urlsplit(url)
        if "@" in parts.netloc:
            return url
        return urlunsplit(
            (
                parts.scheme,
                f":{quote(password)}@{parts.netloc}",
                parts.path,
                parts.query,
                parts.fragment,
            )
        )

    @property
    def vercel_ai_gateway_api_key(self) -> str:
        return self.VERCEL_AI_GATEWAY_API_KEY.strip() or self.AI_GATEWAY_API_KEY.strip()

    @property
    def kilocode_api_key(self) -> str:
        return self.KILOCODE_API_KEY.strip() or self.KILO_API_KEY.strip()

    @property
    def ai_allowed_free_statuses_list(self) -> list[str]:
        return [
            status.strip() for status in self.AI_ALLOWED_FREE_STATUSES.split(",") if status.strip()
        ]

    @property
    def ai_account_quota_providers_list(self) -> list[str]:
        return [
            provider.strip()
            for provider in self.AI_ACCOUNT_QUOTA_PROVIDERS.split(",")
            if provider.strip()
        ]

    @property
    def ai_enabled_providers_list(self) -> list[str]:
        return [
            provider.strip()
            for provider in self.AI_ENABLED_PROVIDERS.split(",")
            if provider.strip()
        ]

    def ai_provider_enabled(self, provider: str) -> bool:
        # MOVED VERBATIM from src.core.config.Settings.ai_provider_enabled.
        # Not one of the six named derived properties, but load-bearing:
        # providers/all.py:configured_adapters() calls this ~16 times to gate
        # every provider lane, so it must travel with ai_enabled_providers_list.
        enabled = set(self.ai_enabled_providers_list)
        return not enabled or provider in enabled

    @property
    def ai_huggingface_routed_provider_allowlist(self) -> list[str]:
        # MOVED VERBATIM from src.core.config.Settings.ai_huggingface_routed_provider_allowlist.
        # Read directly by providers/all.py's Hugging Face adapter.
        return [
            provider.strip()
            for provider in self.AI_HUGGINGFACE_ROUTED_PROVIDER_ALLOWLIST.split(",")
            if provider.strip()
        ]


gateway_settings = GatewaySettings()
