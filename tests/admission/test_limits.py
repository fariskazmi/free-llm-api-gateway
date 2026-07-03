"""Pure-parsing tests for the per-provider rate-limit registry (P1 Task 5).

No `redis` marker: `parse_provider_rate_limits`/`effective_limits` touch no
I/O -- only strings and settings fields -- so these run in the default
(non-redis) test lane.
"""

from __future__ import annotations

from llm_gateway.admission.limits import effective_limits, parse_provider_rate_limits
from llm_gateway.settings import GatewaySettings


class TestParseProviderRateLimits:
    def test_parses_all_16_default_providers(self):
        parsed = parse_provider_rate_limits(GatewaySettings().AI_PROVIDER_RATE_LIMITS)
        assert len(parsed) == 16
        assert parsed == {
            "gemini": (8, 200),
            "openrouter": (15, 150),
            "nvidia": (30, 1000),
            "cloudflare": (20, 1000),
            "mistral": (30, 500),
            "cerebras": (25, 900),
            "opencodezen": (10, 500),
            "groq": (25, 900),
            "cohere": (15, 900),
            "github_models": (10, 150),
            "huggingface": (25, 500),
            "vercel_ai_gateway": (10, 500),
            "zai": (10, 500),
            "llm7": (10, 500),
            "kilocode": (10, 500),
            "ollama_cloud": (15, 500),
        }

    def test_empty_string_returns_empty_dict(self):
        assert parse_provider_rate_limits("") == {}

    def test_malformed_entries_are_logged_and_skipped_valid_ones_kept(self, caplog):
        raw = (
            "gemini=8/200,"  # valid
            "garbage,"  # no '='
            "=5/10,"  # empty provider name
            "noslash=5,"  # no '/'
            "badnum=x/y,"  # non-integer RPM/RPD
            "half=5/notanumber,"  # non-integer RPD only
            "groq=25/900"  # valid
        )
        with caplog.at_level("WARNING"):
            parsed = parse_provider_rate_limits(raw)
        assert parsed == {"gemini": (8, 200), "groq": (25, 900)}
        # Every malformed chunk logged a warning via the module logger (never raises).
        assert len(caplog.records) == 5

    def test_whitespace_is_tolerated_around_entries_keys_and_values(self):
        raw = " gemini = 8 / 200 ,  groq=25/900  ,\tcohere\t=\t15\t/\t900"
        parsed = parse_provider_rate_limits(raw)
        assert parsed == {"gemini": (8, 200), "groq": (25, 900), "cohere": (15, 900)}

    def test_blank_entries_between_commas_are_ignored(self):
        assert parse_provider_rate_limits("gemini=8/200,,groq=25/900,") == {
            "gemini": (8, 200),
            "groq": (25, 900),
        }

    def test_duplicate_provider_last_one_wins(self):
        assert parse_provider_rate_limits("gemini=8/200,gemini=1/1") == {"gemini": (1, 1)}

    def test_negative_and_zero_values_still_parse_as_integers(self):
        # Parsing is purely syntactic; clamping to sane floors is effective_limits' job.
        assert parse_provider_rate_limits("weird=0/-5") == {"weird": (0, -5)}


class TestEffectiveLimits:
    def test_unknown_provider_falls_back_to_configured_defaults(self):
        settings = GatewaySettings(
            AI_PROVIDER_RATE_LIMITS="",
            AI_RATE_LIMIT_DEFAULT_RPM=6,
            AI_RATE_LIMIT_DEFAULT_RPD=200,
            AI_RATE_LIMIT_SAFETY_FACTOR=1.0,
        )
        assert effective_limits("not-a-real-provider", settings) == (6, 200)

    def test_known_provider_uses_its_published_limits_not_the_default(self):
        settings = GatewaySettings(
            AI_PROVIDER_RATE_LIMITS="groq=25/900",
            AI_RATE_LIMIT_DEFAULT_RPM=6,
            AI_RATE_LIMIT_DEFAULT_RPD=200,
            AI_RATE_LIMIT_SAFETY_FACTOR=1.0,
        )
        assert effective_limits("groq", settings) == (25, 900)

    def test_safety_factor_applied_multiplicatively_and_floored(self):
        settings = GatewaySettings(
            AI_PROVIDER_RATE_LIMITS="groq=25/900",
            AI_RATE_LIMIT_SAFETY_FACTOR=0.8,
        )
        # floor(25 * 0.8) = 20, floor(900 * 0.8) = 720
        assert effective_limits("groq", settings) == (20, 720)

    def test_safety_factor_floor_rounds_down_not_to_nearest(self):
        settings = GatewaySettings(
            AI_PROVIDER_RATE_LIMITS="odd=7/7",
            AI_RATE_LIMIT_SAFETY_FACTOR=0.8,
        )
        # 7 * 0.8 = 5.6 -> floors to 5, not rounds to 6
        assert effective_limits("odd", settings) == (5, 5)

    def test_safety_factor_never_drives_a_limit_to_zero(self):
        settings = GatewaySettings(
            AI_PROVIDER_RATE_LIMITS="tiny=1/1",
            AI_RATE_LIMIT_SAFETY_FACTOR=0.8,
        )
        # floor(1 * 0.8) = 0 for both -- must clamp to the min of 1, not 0
        # (0 would permanently starve the lane; see rate_bucket's rpm<=0 note).
        assert effective_limits("tiny", settings) == (1, 1)

    def test_safety_factor_of_one_is_a_passthrough(self):
        settings = GatewaySettings(
            AI_PROVIDER_RATE_LIMITS="groq=25/900",
            AI_RATE_LIMIT_SAFETY_FACTOR=1.0,
        )
        assert effective_limits("groq", settings) == (25, 900)

    def test_default_settings_produce_the_documented_16_provider_registry_size(self):
        settings = GatewaySettings()
        parsed = parse_provider_rate_limits(settings.AI_PROVIDER_RATE_LIMITS)
        assert len(parsed) == 16
        for provider in parsed:
            rpm, rpd = effective_limits(provider, settings)
            assert rpm >= 1
            assert rpd >= 1
