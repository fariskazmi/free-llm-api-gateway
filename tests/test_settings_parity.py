"""GatewaySettings must resolve identically to the app Settings for every shared field.

This is the guard that makes the engine's config repoint a no-op: both classes
read the same env/.env, so every consumed value must be equal.
"""

from src.core.config import Settings, _is_placeholder_secret
from llm_gateway.settings import GatewaySettings, is_placeholder_secret

DERIVED_PROPERTIES = (
    "app_redis_url",
    "vercel_ai_gateway_api_key",
    "kilocode_api_key",
    "ai_enabled_providers_list",
    "ai_allowed_free_statuses_list",
    "ai_account_quota_providers_list",
    # Not in the brief's original six, but discovered load-bearing at repoint
    # time: providers/all.py (one of the 6 repointed engine files) reads this
    # property directly, so it must never drift either.
    "ai_huggingface_routed_provider_allowlist",
)

# P1 admission-control fields (Task 5+) are gateway-native: the router engine
# now owns rate-limit/admission config that the host app has no concept of,
# so there is no app counterpart to compare against and no drift to guard.
# The parity loop below skips anything with `not hasattr(app, name)`, which
# would otherwise silently widen to cover *any* future field someone forgets
# to add to the app Settings too -- this explicit allowlist plus the
# companion test below closes that hole: a new gateway-only field must be
# added here deliberately, or the companion test fails.
GATEWAY_ONLY_FIELDS = {
    "AI_ADMISSION_MODE",
    "AI_RATE_LIMIT_SAFETY_FACTOR",
    "AI_PROVIDER_RATE_LIMITS",
    "AI_RATE_LIMIT_DEFAULT_RPM",
    "AI_RATE_LIMIT_DEFAULT_RPD",
    # P1.8 gateway service/client config — no host-app counterpart.
    "LLM_GATEWAY_AUTH_TOKEN",
    "LLM_GATEWAY_URL",
    "LLM_GATEWAY_CONTROL_LOCK_TTL_SECONDS",
}


def test_every_gateway_field_matches_app_settings():
    app = Settings()
    gw = GatewaySettings()
    for name in GatewaySettings.model_fields:
        if not hasattr(app, name):
            continue
        assert getattr(gw, name) == getattr(app, name), f"drift on {name}"


def test_gateway_only_fields_are_explicitly_allowlisted():
    """Anything the parity loop above skips (no app counterpart) must be
    named in GATEWAY_ONLY_FIELDS -- and nothing else. This is what stops a
    field silently losing parity coverage: if a new gateway-only field is
    added without updating the allowlist, or a listed field regains an app
    counterpart without being removed from it, this test catches the drift.
    """
    app = Settings()
    actual_gateway_only = {name for name in GatewaySettings.model_fields if not hasattr(app, name)}
    assert actual_gateway_only == GATEWAY_ONLY_FIELDS


def test_derived_properties_match():
    app = Settings()
    gw = GatewaySettings()
    for name in DERIVED_PROPERTIES:
        assert getattr(gw, name) == getattr(app, name), f"drift on property {name}"


def test_is_placeholder_secret_is_single_sourced():
    assert _is_placeholder_secret is is_placeholder_secret
    assert is_placeholder_secret("")
    assert not is_placeholder_secret("sk-real-key-123456")


def test_ai_provider_enabled_matches():
    """ai_provider_enabled is a method (not a bare property), so it needs its
    own behavioral check: providers/all.py:configured_adapters() calls it ~16
    times to gate every provider lane, so drift here breaks AI routing.
    """
    app = Settings()
    gw = GatewaySettings()
    for provider in (*app.ai_enabled_providers_list, "not-a-real-provider"):
        assert gw.ai_provider_enabled(provider) == app.ai_provider_enabled(provider)
