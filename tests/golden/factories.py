"""Record factories for the golden matrix.

Field names are taken from
``src/llm_gateway/engine/model_registry.py::ProviderModelRecord``; the record is
constructed to be routable under ``AI_REQUIRE_VERIFIED_FREE=True``:

  * ``source="api"`` (NOT a ``static_*`` hint, which ``_record_is_certified_free``
    rejects outright),
  * ``free_status=EXPLICIT_FREE`` — ``"explicit_free"`` is in the default
    ``AI_ALLOWED_FREE_STATUSES`` so ``_record_free_policy_allows`` passes for every
    provider (ACCOUNT_QUOTA_FREE would only pass for the account-quota allowlist),
  * ``certification_status=CERTIFIED`` — with no durable state loaded,
    ``_effective_certification_status`` returns the record's own status, so this
    satisfies ``_record_is_certified_free`` without seeding per-credential state,
  * full JSON capabilities ``{"text","json","json_prompt","json_object",
    "json_schema"}`` + native ``{"json_object","json_schema"}`` so the record
    supports the ``{"json_prompt"}`` requirement the ``product_enrichment`` routing
    profile derives for schema requests, and every forced structured-output mode.
"""

import time

from llm_gateway.engine.model_registry import (
    AvailabilityStatus,
    CertificationStatus,
    FreeStatus,
    ProviderModelRecord,
)

MODEL_FOR_PROVIDER = {
    "gemini": "gemini-2.0-flash",
    "openrouter": "meta-llama/llama-3.3-70b:free",
    "nvidia": "meta/llama-3.3-70b",
    "cloudflare": "@cf/meta/llama-3.1-8b",
    "mistral": "mistral-small-latest",
    "cerebras": "llama3.3-70b",
    "opencodezen": "zen-default",
    "groq": "llama-3.3-70b-versatile",
    "cohere": "command-r",
    "github_models": "gpt-4o-mini",
    "huggingface": "meta-llama/Llama-3.3-70B:cheapest",
    "vercel_ai_gateway": "vercel/llama-3.3",
    "zai": "glm-4-flash",
    "llm7": "llm7-default",
    "kilocode": "kilo-default",
    "ollama_cloud": "llama3.3",
}


def build_certified_record(*, provider: str, model_id: str) -> ProviderModelRecord:
    """A certified, free, fully JSON-capable record routable in verified-free mode."""
    now = time.time()
    return ProviderModelRecord(
        provider=provider,
        model_id=model_id,
        display_name=model_id,
        capabilities={"text", "json", "json_prompt", "json_object", "json_schema"},
        context_window=128000,
        free_status=FreeStatus.EXPLICIT_FREE,
        free_reason="golden fixture: explicit-free certified record",
        source="api",
        last_seen_at=now,
        native_response_formats={"json_object", "json_schema"},
        availability_status=AvailabilityStatus.AVAILABLE,
        certification_status=CertificationStatus.CERTIFIED,
        certified_at=now,
        last_success_at=now,
    )


def install_single_candidate(pool, provider: str) -> str:
    """Give the pool exactly one routable (certified, free) record for ``provider``.

    Returns the model id. ``set_dynamic_records`` takes ``(provider, records)`` as
    positional args (verified in the facade), so only this provider produces a
    candidate even though every provider is key-configured.
    """
    model_id = MODEL_FOR_PROVIDER[provider]
    record = build_certified_record(provider=provider, model_id=model_id)
    pool.set_dynamic_records(provider, [record])
    return model_id


def build_json_prompt_only_record(*, provider: str, model_id: str) -> ProviderModelRecord:
    """Same routable certified/free record as :func:`build_certified_record`, but
    capability-restricted to ``{"text", "json_prompt"}`` with NO native
    ``json_object``/``json_schema`` support declared.

    Used to characterize the G4 critical-finding fix: a schema-backed request
    that does NOT force ``structured_output_mode`` must still resolve against a
    candidate that only declares the ``json_prompt`` salvage capability (the
    common shape on a free-tier pool) rather than hard-forcing a mode the
    candidate never claimed and exhausting the fallback walk.
    """
    now = time.time()
    return ProviderModelRecord(
        provider=provider,
        model_id=model_id,
        display_name=model_id,
        capabilities={"text", "json_prompt"},
        context_window=128000,
        free_status=FreeStatus.EXPLICIT_FREE,
        free_reason="golden fixture: json_prompt-only certified record",
        source="api",
        last_seen_at=now,
        native_response_formats=set(),
        availability_status=AvailabilityStatus.AVAILABLE,
        certification_status=CertificationStatus.CERTIFIED,
        certified_at=now,
        last_success_at=now,
    )


def install_json_prompt_only_candidate(pool, provider: str) -> str:
    """Like :func:`install_single_candidate`, but the sole candidate is
    capability-restricted to ``json_prompt`` only (see
    :func:`build_json_prompt_only_record`)."""
    model_id = MODEL_FOR_PROVIDER[provider]
    record = build_json_prompt_only_record(provider=provider, model_id=model_id)
    pool.set_dynamic_records(provider, [record])
    return model_id
