"""Golden contract matrix: 16 providers x 3 structured-output modes.

Each case drives a real generation through the SDK -> InProcessTransport ->
engine, stubbing ONLY the provider HTTP/SDK boundary. The transcript per
(provider, mode) is shaped to the provider's real parse path, so a green case
proves the engine builds the request and parses/salvages the response exactly as
in production. A completeness gate keeps the fixture set exhaustive.
"""

import pathlib

import pytest
from pydantic import BaseModel

from llm_gateway.engine.model_pool_facade import (
    AI_METRIC_PROVIDERS,
    STRUCTURED_OUTPUT_MODES,
)
from tests.golden.factories import install_single_candidate


class GoldenResult(BaseModel):
    category_slug: str
    confidence: float


HTTP_PROVIDERS = [p for p in AI_METRIC_PROVIDERS if p != "gemini"]


def test_matrix_is_complete():
    have = {f.stem for f in (pathlib.Path(__file__).parent / "transcripts").glob("*.json")}
    want = {f"{p}__{m}" for p in AI_METRIC_PROVIDERS for m in STRUCTURED_OUTPUT_MODES}
    assert want <= have, f"missing transcripts: {sorted(want - have)}"


@pytest.mark.parametrize("provider", HTTP_PROVIDERS)
@pytest.mark.parametrize("mode", STRUCTURED_OUTPUT_MODES)
async def test_httpx_provider_golden(golden_pool, golden_client, stub_httpx, provider, mode):
    model_id = install_single_candidate(golden_pool, provider)
    stub_httpx.update(provider=provider, mode=mode)

    generation = await golden_client.generate_with_metadata(
        "categorize: AGV K6 helmet",
        response_schema=GoldenResult,
        structured_output_mode=mode,
        feature_name="golden",
    )

    assert isinstance(generation.result, GoldenResult)
    assert generation.result.category_slug == "helmets"
    assert generation.result.confidence == 0.93
    assert generation.provider == provider
    assert generation.model == model_id
    assert generation.structured_output_mode == mode
    assert generation.schema_name == "GoldenResult"
    assert generation.feature_name == "golden"
    assert generation.duration_ms >= 0
    assert stub_httpx["requests"], "no HTTP request reached the provider stub"


@pytest.mark.parametrize("mode", STRUCTURED_OUTPUT_MODES)
async def test_gemini_golden(golden_pool, golden_client, stub_gemini, mode):
    model_id = install_single_candidate(golden_pool, "gemini")
    stub_gemini["mode"] = mode

    generation = await golden_client.generate_with_metadata(
        "categorize: AGV K6 helmet",
        response_schema=GoldenResult,
        structured_output_mode=mode,
        feature_name="golden",
    )

    assert isinstance(generation.result, GoldenResult)
    assert generation.result.category_slug == "helmets"
    assert generation.result.confidence == 0.93
    assert generation.provider == "gemini"
    assert generation.model == model_id
    assert generation.structured_output_mode == mode
    assert generation.schema_name == "GoldenResult"
    assert generation.feature_name == "golden"
    assert stub_gemini["requests"], "no request reached the gemini SDK stub"

    if mode == "json_schema":
        # Regression guard: only "json_schema" mode puts response_schema on the
        # genai config at all (_build_request's "json_object"/"json_prompt"
        # branches never pass response_schema to _gemini_generation_config), so
        # this is the only mode where the WireSchemaShim substitution in
        # _gemini_generation_config (~model_pool_facade.py:2024) is exercised.
        #
        # That substitution exists because the installed google-genai SDK
        # silently coerces a raw (non-dict, non-class) response_schema object
        # into an EMPTY types.Schema() -- no exception -- and this stub's fake
        # generate_content() ignores `config` entirely, so deleting the
        # substitution would leave the whole suite green while production
        # Gemini structured output silently breaks. Assert the handoff
        # directly instead of relying on a one-off manual probe.
        cfg = stub_gemini["configs"][-1]
        handed = (
            cfg.get("response_schema")
            if isinstance(cfg, dict)
            else getattr(cfg, "response_schema", None)
        )
        assert (handed is GoldenResult) or (
            isinstance(handed, dict) and handed == GoldenResult.model_json_schema()
        ), (
            "gemini must receive the live Pydantic class (in-process) or the plain "
            "json-schema dict (wire path); "
            f"got {type(handed)!r} — a raw WireSchemaShim here means the "
            "_gemini_generation_config substitution regressed"
        )
