"""Pins the byte-level client contract of the LLM gateway."""

import dataclasses

from llm_gateway import contract


def test_sentinel_strings_are_pinned():
    assert (
        contract.PROVIDER_EXHAUSTION_MESSAGE
        == "No AI models available across any configured provider"
    )
    assert (
        contract.INVENTORY_WARMING_MESSAGE
        == "AI provider inventory is warming; generation deferred"
    )
    assert contract.NO_PROVIDER_KEYS_MESSAGE == "No AI provider API keys are configured"


def test_sentinel_matches_every_consumer_side_literal():
    """7 modules hard-code the sentinel; the contract constant must equal all of them."""
    from src.workers.ai import auto_resolver, categorizer, deduplicator, ops_summarizer
    from src.workers.ai import product_extractor
    from src.workers.tasks import ai_categorize, ai_second_pass

    for module in (
        auto_resolver, categorizer, deduplicator, ops_summarizer,
        product_extractor, ai_categorize, ai_second_pass,
    ):
        assert module.PROVIDER_EXHAUSTION_MESSAGE == contract.PROVIDER_EXHAUSTION_MESSAGE


def test_exception_identity_across_all_import_paths():
    """The classes reachable via legacy paths must BE the contract classes (isinstance safety)."""
    from llm_gateway.engine.model_pool_facade import (
        AIConfigurationError, AIInventoryWarmingError, AllModelsExhaustedError,
    )
    from llm_gateway.engine import model_pool_facade as facade

    assert AllModelsExhaustedError is contract.AllModelsExhaustedError
    assert AIInventoryWarmingError is contract.AIInventoryWarmingError
    assert AIConfigurationError is contract.AIConfigurationError
    assert facade.AllModelsExhaustedError is contract.AllModelsExhaustedError


def test_exception_hierarchy():
    assert issubclass(contract.AIInventoryWarmingError, contract.AllModelsExhaustedError)
    assert not issubclass(contract.AIConfigurationError, contract.AllModelsExhaustedError)
    assert issubclass(contract.GatewayTimeoutError, contract.GatewayUnavailableError)
    # Transport faults must NOT masquerade as exhaustion (defer-vs-fail semantics).
    assert not issubclass(contract.GatewayUnavailableError, contract.AllModelsExhaustedError)


def test_exhaustion_predicate_semantics():
    """Mirror of _is_provider_exhaustion in categorizer.py / ai_categorize.py."""
    def _is_provider_exhaustion(exc: Exception) -> bool:
        return isinstance(exc, contract.AllModelsExhaustedError) or (
            isinstance(exc, contract.AIConfigurationError)
            and contract.PROVIDER_EXHAUSTION_MESSAGE in str(exc)
        )

    assert _is_provider_exhaustion(
        contract.AllModelsExhaustedError(contract.PROVIDER_EXHAUSTION_MESSAGE)
    )
    assert _is_provider_exhaustion(
        contract.AIInventoryWarmingError(contract.INVENTORY_WARMING_MESSAGE)
    )
    assert _is_provider_exhaustion(
        contract.AIConfigurationError(contract.PROVIDER_EXHAUSTION_MESSAGE)
    )
    assert not _is_provider_exhaustion(
        contract.AIConfigurationError(contract.NO_PROVIDER_KEYS_MESSAGE)
    )
    assert not _is_provider_exhaustion(contract.GatewayUnavailableError("gateway down"))


def test_model_generation_shape():
    fields = [f.name for f in dataclasses.fields(contract.ModelGeneration)]
    assert fields == [
        "result", "provider", "model", "attempt", "prompt_hash", "schema_name",
        "feature_name", "duration_ms", "routing_profile", "structured_output_mode",
        "fallback_rank", "credential_id", "credential_label",
    ]
    gen = contract.ModelGeneration(
        result={"ok": True}, provider="groq", model="llama-3.3-70b", attempt=1,
        prompt_hash="ab12", schema_name="X", feature_name="f", duration_ms=10.0,
    )
    assert gen.model_used == "groq:llama-3.3-70b"
    assert dataclasses.replace(gen, credential_id="cred-abc123def456").model_used == (
        "groq[cred-abc123def456]:llama-3.3-70b"
    )


def test_credential_id_format_is_pinned():
    import hashlib
    from llm_gateway.engine.provider_credentials import _credential_id

    expected = "cred-" + hashlib.sha256(b"groq\x00\x00sk-test-1").hexdigest()[:12]
    assert _credential_id("groq", "sk-test-1") == expected
    # account_id=None and account_id="" must hash identically
    assert _credential_id("groq", "sk-test-1", None) == _credential_id("groq", "sk-test-1", "")


def test_host_redis_is_the_app_proxy_object():
    from src.core import redis as core_redis
    from llm_gateway import _host

    assert _host.redis_client is core_redis.redis_client
