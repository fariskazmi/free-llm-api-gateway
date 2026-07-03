"""OpenAI-compatible ``POST /v1/chat/completions`` (P2.2).

Hermetic seams (mirrors test_app.py + test_consumers.py):
* Provider pool — ``model_pool.generate_with_metadata`` is monkeypatched at the
  singleton; ``serve_generate`` (pool=None) resolves that same singleton, so the
  whole route → serialize → response path runs with a captured/canned generation.
* Consumer auth — ``consumers.authenticate_bearer`` is stubbed to return a fixed
  ``Consumer`` and ``consumers._rate_bucket`` to an allow/deny bucket, so no DB or
  Redis is touched. The request-mapping table is the contract and is pinned via
  the stub's captured ``generate_with_metadata`` kwargs.
"""

import json
import math

import httpx

from llm_gateway import contract
from llm_gateway.engine.model_pool_facade import model_pool
from llm_gateway.service import app as app_module
from llm_gateway.service import consumers


# ── Harness ──────────────────────────────────────────────────────────────────────


def _client() -> httpx.AsyncClient:
    transport = httpx.ASGITransport(app=app_module.app)
    return httpx.AsyncClient(transport=transport, base_url="http://gateway.test")


_AUTH_HEADERS = {"Authorization": "Bearer lgw_testtoken"}


class _AllowBucket:
    async def check_and_consume(self, lane, rpm_limit, rpd_limit, now_ms=None):
        return consumers.RateDecision(
            allowed=True, reason="", retry_after_ms=0, rpm_used=1, rpd_used=1
        )


class _DenyBucket:
    async def check_and_consume(self, lane, rpm_limit, rpd_limit, now_ms=None):
        return consumers.RateDecision(
            allowed=False, reason="rpm", retry_after_ms=1500, rpm_used=rpm_limit, rpd_used=rpd_limit
        )


def _pass_auth(monkeypatch, *, bucket=None):
    consumer = consumers.Consumer(
        id="consumer-1", name="acme", rpm_limit=100, rpd_limit=1000, enabled=True
    )

    async def _fake_authenticate(token):
        return consumer

    monkeypatch.setattr(consumers, "authenticate_bearer", _fake_authenticate)
    monkeypatch.setattr(consumers, "_rate_bucket", lambda: bucket or _AllowBucket())
    return consumer


def _stub_generation(monkeypatch, *, result, provider="gemini", model="gemini-2.5-flash",
                     prompt_hash="abc123def4567890", schema_name=None,
                     duration_ms=12.0, fallback_rank=None, credential_id=None):
    """Install a capturing ``generate_with_metadata`` stub; return the captured dict."""
    captured: dict = {}
    generation = contract.ModelGeneration(
        result=result,
        provider=provider,
        model=model,
        attempt=1,
        prompt_hash=prompt_hash,
        schema_name=schema_name,
        feature_name="openai_compat",
        duration_ms=duration_ms,
        fallback_rank=fallback_rank,
        credential_id=credential_id,
    )

    async def _gen(**kwargs):
        captured.update(kwargs)
        return generation

    monkeypatch.setattr(model_pool, "generate_with_metadata", _gen)
    return captured


def _raise_generation(monkeypatch, exc):
    async def _gen(**_kwargs):
        raise exc

    monkeypatch.setattr(model_pool, "generate_with_metadata", _gen)


def _parse_sse_chunks(text: str) -> list[dict]:
    """Parse a fake-streamed SSE body into decoded ``chat.completion.chunk`` dicts.

    Asserts the standard framing (each event is one blank-line-delimited
    ``data: <json>`` block) and that the stream is terminated by the literal
    ``data: [DONE]`` sentinel, which is NOT included in the returned list.
    """
    blocks = [b for b in text.split("\n\n") if b]
    assert blocks, "expected at least one SSE event"
    assert blocks[-1] == "data: [DONE]", blocks[-1]
    chunks = []
    for block in blocks[:-1]:
        assert block.startswith("data: "), block
        chunks.append(json.loads(block[len("data: "):]))
    return chunks


# ── Success round-trip ───────────────────────────────────────────────────────────


async def test_plain_completion_round_trip(monkeypatch):
    _pass_auth(monkeypatch)
    _stub_generation(monkeypatch, result="Hi there!")

    async with _client() as client:
        resp = await client.post(
            "/v1/chat/completions",
            headers=_AUTH_HEADERS,
            json={"messages": [{"role": "user", "content": "Hello"}]},
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["object"] == "chat.completion"
    assert body["id"] == "chatcmpl-abc123def4567890"
    assert body["id"].startswith("chatcmpl-")
    assert body["model"] == "gemini/gemini-2.5-flash"
    assert isinstance(body["created"], int) and body["created"] > 0
    choice = body["choices"][0]
    assert choice["index"] == 0
    assert choice["finish_reason"] == "stop"
    assert choice["message"] == {"role": "assistant", "content": "Hi there!"}
    # Provider/model attribution headers.
    assert resp.headers["X-LLM-Gateway-Provider"] == "gemini"
    assert resp.headers["X-LLM-Gateway-Model"] == "gemini-2.5-flash"


async def test_json_schema_response_format_content_is_json_string(monkeypatch):
    _pass_auth(monkeypatch)
    parsed = {"temp": 72, "unit": "F"}
    captured = _stub_generation(monkeypatch, result=parsed, schema_name="Weather")
    schema = {"type": "object", "properties": {"temp": {"type": "integer"}}, "required": ["temp"]}

    async with _client() as client:
        resp = await client.post(
            "/v1/chat/completions",
            headers=_AUTH_HEADERS,
            json={
                "messages": [{"role": "user", "content": "weather?"}],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "Weather", "schema": schema},
                },
            },
        )

    assert resp.status_code == 200
    # Second-class path: parsed dict is emitted as a JSON *string*, not an object.
    content = resp.json()["choices"][0]["message"]["content"]
    assert content == json.dumps(parsed)
    assert json.loads(content) == parsed
    # G4 critical-finding fix: the schema (schema_name + json_schema) still flows
    # through into GenerateRequest -- that's the real enforcement path (the shim
    # mode-ladder guarantees schema-SHAPED JSON; the consumer hydrates its own
    # Pydantic class for authoritative validation) -- but structured_output_mode
    # is NOT forced. Forcing it made the engine's _structured_modes_for_record
    # short-circuit to a single mode regardless of a candidate's declared
    # capability, burning the fallback walk on json_prompt-only free-tier
    # providers. Leaving it None lets the engine pick the best mode PER CANDIDATE
    # and degrade gracefully down the salvage ladder.
    shim = captured["response_schema"]
    assert shim.__name__ == "Weather"
    assert shim.model_json_schema() == schema
    assert captured["structured_output_mode"] is None


async def test_json_object_response_format_sets_structured_mode(monkeypatch):
    _pass_auth(monkeypatch)
    captured = _stub_generation(monkeypatch, result="{}")

    async with _client() as client:
        resp = await client.post(
            "/v1/chat/completions",
            headers=_AUTH_HEADERS,
            json={
                "messages": [{"role": "user", "content": "json please"}],
                "response_format": {"type": "json_object"},
            },
        )

    assert resp.status_code == 200
    assert captured["structured_output_mode"] == "json_object"
    assert captured["response_schema"] is None  # json_object carries no schema


# ── Message mapping (pinned via captured kwargs) ─────────────────────────────────


async def test_multi_turn_mapping_pins_transcript_and_system_concat(monkeypatch):
    _pass_auth(monkeypatch)
    captured = _stub_generation(monkeypatch, result="ok")

    async with _client() as client:
        resp = await client.post(
            "/v1/chat/completions",
            headers=_AUTH_HEADERS,
            json={
                "messages": [
                    {"role": "system", "content": "You are a bot."},
                    {"role": "system", "content": "Be concise."},
                    {"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "Hello!"},
                    {"role": "user", "content": "How are you?"},
                ]
            },
        )

    assert resp.status_code == 200
    assert captured["system_instruction"] == "You are a bot.\n\nBe concise."
    assert captured["contents"] == "User: Hi\n\nAssistant: Hello!\n\nUser: How are you?"


async def test_single_turn_user_only_is_bare_content(monkeypatch):
    _pass_auth(monkeypatch)
    captured = _stub_generation(monkeypatch, result="ok")

    async with _client() as client:
        resp = await client.post(
            "/v1/chat/completions",
            headers=_AUTH_HEADERS,
            json={
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "Just this"},
                ]
            },
        )

    assert resp.status_code == 200
    # One user turn -> bare content, no "User:" prefix (system is still concatenated).
    assert captured["contents"] == "Just this"
    assert captured["system_instruction"] == "sys"


async def test_no_system_single_user_has_no_system_instruction(monkeypatch):
    _pass_auth(monkeypatch)
    captured = _stub_generation(monkeypatch, result="ok")

    async with _client() as client:
        resp = await client.post(
            "/v1/chat/completions",
            headers=_AUTH_HEADERS,
            json={"messages": [{"role": "user", "content": "solo"}]},
        )

    assert resp.status_code == 200
    assert captured["contents"] == "solo"
    assert captured["system_instruction"] is None


# ── model → routing profile ──────────────────────────────────────────────────────


async def test_model_auto_sets_no_routing_profile(monkeypatch):
    _pass_auth(monkeypatch)
    captured = _stub_generation(monkeypatch, result="ok")

    async with _client() as client:
        resp = await client.post(
            "/v1/chat/completions",
            headers=_AUTH_HEADERS,
            json={"messages": [{"role": "user", "content": "hi"}], "model": "auto"},
        )

    assert resp.status_code == 200
    assert captured["routing_profile"] is None


async def test_model_defaults_to_auto_when_omitted(monkeypatch):
    _pass_auth(monkeypatch)
    captured = _stub_generation(monkeypatch, result="ok")

    async with _client() as client:
        resp = await client.post(
            "/v1/chat/completions",
            headers=_AUTH_HEADERS,
            json={"messages": [{"role": "user", "content": "hi"}]},
        )

    assert resp.status_code == 200
    assert captured["routing_profile"] is None


async def test_model_known_profile_passes_through(monkeypatch):
    _pass_auth(monkeypatch)
    captured = _stub_generation(monkeypatch, result="ok")

    async with _client() as client:
        resp = await client.post(
            "/v1/chat/completions",
            headers=_AUTH_HEADERS,
            json={"messages": [{"role": "user", "content": "hi"}], "model": "smart_search"},
        )

    assert resp.status_code == 200
    assert captured["routing_profile"] == "smart_search"


async def test_model_unknown_returns_400_pinning_unsupported(monkeypatch):
    _pass_auth(monkeypatch)
    _stub_generation(monkeypatch, result="ok")

    async with _client() as client:
        resp = await client.post(
            "/v1/chat/completions",
            headers=_AUTH_HEADERS,
            json={"messages": [{"role": "user", "content": "hi"}], "model": "gpt-4o"},
        )

    assert resp.status_code == 400
    detail = resp.json()["detail"].lower()
    assert "pinning" in detail and "gpt-4o" in resp.json()["detail"]


# Conformance set: every `routing_profile="..."` string mgp's workers pass today.
# Enumerated from the mgp repo root via:
#   grep -rhoE 'routing_profile="[a-z_]+"' backend/src/ | sort -u
# Mirrors mgp's usage as of the final cross-repo review (2026-07-03) -- re-run
# that grep against mgp before trusting this as exhaustive after mgp adds a new
# AI worker / routing profile.
_MGP_USED_ROUTING_PROFILES = (
    "admin_summary",
    "data_extraction",
    "narrative_quality",
    "product_enrichment",
    "smart_search",
)


async def test_all_mgp_routing_profiles_accepted(monkeypatch):
    """Every mgp-used routing_profile must map through without a 400.

    Regression guard: the OLD in-process engine tolerated ANY profile string via
    ``ROUTING_PROFILE_DEFAULTS.get(routing_profile, {})``. The v1 HTTP surface's
    ``_map_model`` is strict instead: it 400s on anything that is not a literal
    key in ``ROUTING_PROFILE_DEFAULTS`` (see ``_map_model`` above). That silently
    broke ``data_extraction`` (mgp's ``fit_signal_miner``) until it was added to
    ``ROUTING_PROFILE_DEFAULTS``. This test pins the full mgp conformance set so
    the next new mgp profile fails loudly HERE instead of 400ing in production.
    """
    _pass_auth(monkeypatch)

    for profile in _MGP_USED_ROUTING_PROFILES:
        captured = _stub_generation(monkeypatch, result="ok")
        async with _client() as client:
            resp = await client.post(
                "/v1/chat/completions",
                headers=_AUTH_HEADERS,
                json={"messages": [{"role": "user", "content": "hi"}], "model": profile},
            )
        assert resp.status_code == 200, f"{profile!r}: {resp.status_code} {resp.text}"
        assert captured["routing_profile"] == profile


# ── Unsupported capabilities ─────────────────────────────────────────────────────


async def test_tools_returns_400(monkeypatch):
    _pass_auth(monkeypatch)
    _stub_generation(monkeypatch, result="ok")

    async with _client() as client:
        resp = await client.post(
            "/v1/chat/completions",
            headers=_AUTH_HEADERS,
            json={
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [{"type": "function", "function": {"name": "f"}}],
            },
        )

    assert resp.status_code == 400
    assert "tools" in resp.json()["detail"].lower()


async def test_function_call_returns_400(monkeypatch):
    _pass_auth(monkeypatch)
    _stub_generation(monkeypatch, result="ok")

    async with _client() as client:
        resp = await client.post(
            "/v1/chat/completions",
            headers=_AUTH_HEADERS,
            json={"messages": [{"role": "user", "content": "hi"}], "function_call": "auto"},
        )

    assert resp.status_code == 400
    assert "function_call" in resp.json()["detail"].lower()


# ── Ignored knobs + empty messages ───────────────────────────────────────────────


async def test_temperature_and_friends_ignored_no_error(monkeypatch):
    _pass_auth(monkeypatch)
    captured = _stub_generation(monkeypatch, result="ok")

    async with _client() as client:
        resp = await client.post(
            "/v1/chat/completions",
            headers=_AUTH_HEADERS,
            json={
                "messages": [{"role": "user", "content": "hi"}],
                "temperature": 0.9,
                "top_p": 0.5,
                "n": 3,
                "stop": ["\n"],
                "seed": 42,
            },
        )

    assert resp.status_code == 200
    # Silently dropped: none of these reach the engine.
    assert "temperature" not in captured and "top_p" not in captured


async def test_max_tokens_maps_to_max_output_tokens(monkeypatch):
    _pass_auth(monkeypatch)
    captured = _stub_generation(monkeypatch, result="ok")

    async with _client() as client:
        resp = await client.post(
            "/v1/chat/completions",
            headers=_AUTH_HEADERS,
            json={"messages": [{"role": "user", "content": "hi"}], "max_tokens": 256},
        )

    assert resp.status_code == 200
    assert captured["max_output_tokens"] == 256


async def test_empty_messages_returns_400(monkeypatch):
    _pass_auth(monkeypatch)
    _stub_generation(monkeypatch, result="ok")

    async with _client() as client:
        resp = await client.post(
            "/v1/chat/completions",
            headers=_AUTH_HEADERS,
            json={"messages": [{"role": "system", "content": "only system"}]},
        )

    assert resp.status_code == 400


# ── Usage estimate ───────────────────────────────────────────────────────────────


async def test_usage_estimated_true_and_ceil_math_pinned(monkeypatch):
    _pass_auth(monkeypatch)
    # prompt "Hello world" -> bare single-turn contents (len 11); completion "Hi!" (len 3).
    _stub_generation(monkeypatch, result="Hi!")

    async with _client() as client:
        resp = await client.post(
            "/v1/chat/completions",
            headers=_AUTH_HEADERS,
            json={"messages": [{"role": "user", "content": "Hello world"}]},
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["usage_estimated"] is True
    prompt_tokens = math.ceil(len("Hello world") / 4)  # ceil(11/4) = 3
    completion_tokens = math.ceil(len("Hi!") / 4)  # ceil(3/4) = 1
    assert body["usage"] == {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }
    assert body["usage"] == {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4}


# ── Error envelopes ──────────────────────────────────────────────────────────────


async def test_exhausted_returns_429_envelope_with_verbatim_sentinel(monkeypatch):
    _pass_auth(monkeypatch)
    _raise_generation(
        monkeypatch, contract.AllModelsExhaustedError(contract.PROVIDER_EXHAUSTION_MESSAGE)
    )

    async with _client() as client:
        resp = await client.post(
            "/v1/chat/completions",
            headers=_AUTH_HEADERS,
            json={"messages": [{"role": "user", "content": "hi"}]},
        )

    assert resp.status_code == 429
    assert resp.json() == {
        "error": {
            "type": "insufficient_quota",
            "code": "all_models_exhausted",
            "message": contract.PROVIDER_EXHAUSTION_MESSAGE,
        }
    }


async def test_warming_returns_503_envelope(monkeypatch):
    _pass_auth(monkeypatch)
    _raise_generation(
        monkeypatch, contract.AIInventoryWarmingError(contract.INVENTORY_WARMING_MESSAGE)
    )

    async with _client() as client:
        resp = await client.post(
            "/v1/chat/completions",
            headers=_AUTH_HEADERS,
            json={"messages": [{"role": "user", "content": "hi"}]},
        )

    assert resp.status_code == 503
    err = resp.json()["error"]
    assert err["code"] == "inventory_warming"
    assert err["type"] == "insufficient_quota"
    assert err["message"] == contract.INVENTORY_WARMING_MESSAGE


async def test_config_error_returns_500_envelope(monkeypatch):
    _pass_auth(monkeypatch)
    _raise_generation(monkeypatch, contract.AIConfigurationError(contract.NO_PROVIDER_KEYS_MESSAGE))

    async with _client() as client:
        resp = await client.post(
            "/v1/chat/completions",
            headers=_AUTH_HEADERS,
            json={"messages": [{"role": "user", "content": "hi"}]},
        )

    assert resp.status_code == 500
    err = resp.json()["error"]
    assert err["code"] == "gateway_misconfigured"
    assert err["type"] == "server_error"
    assert err["message"] == contract.NO_PROVIDER_KEYS_MESSAGE


# ── Consumer auth surfacing (P2.1 dependency) ────────────────────────────────────


async def test_consumer_rate_limit_surfaces_429_with_retry_after(monkeypatch):
    # Deny bucket -> ConsumerAuth raises its own 429 + Retry-After BEFORE the
    # route body (provider work) runs. Verify it surfaces through this route.
    _pass_auth(monkeypatch, bucket=_DenyBucket())

    pool_calls = {"n": 0}

    async def _never(**_kwargs):
        pool_calls["n"] += 1
        raise AssertionError("provider work should not run when the consumer is throttled")

    monkeypatch.setattr(model_pool, "generate_with_metadata", _never)

    async with _client() as client:
        resp = await client.post(
            "/v1/chat/completions",
            headers=_AUTH_HEADERS,
            json={"messages": [{"role": "user", "content": "hi"}]},
        )

    assert resp.status_code == 429
    assert resp.headers["retry-after"] == "2"  # ceil(1500ms / 1000)
    assert pool_calls["n"] == 0


async def test_missing_bearer_returns_401(monkeypatch):
    _pass_auth(monkeypatch)  # stubs are irrelevant: no Authorization header is sent
    _stub_generation(monkeypatch, result="ok")

    async with _client() as client:
        resp = await client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}]},
        )

    assert resp.status_code == 401


# ── Streaming (stream: true, fake-stream) ────────────────────────────────────────
#
# The engine has no upstream token-level streaming (backlog item), so generation
# completes in full BEFORE any chunk is emitted; these tests pin the resulting SSE
# chunk sequence, not any latency property.


async def test_stream_happy_path_role_content_stop_done(monkeypatch):
    _pass_auth(monkeypatch)
    _stub_generation(monkeypatch, result="Hi there!", prompt_hash="stream0000000001")

    async with _client() as client:
        resp = await client.post(
            "/v1/chat/completions",
            headers=_AUTH_HEADERS,
            json={"messages": [{"role": "user", "content": "Hello"}], "stream": True},
        )

    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    chunks = _parse_sse_chunks(resp.text)

    assert len(chunks) == 3  # role, one content piece ("Hi there!" is short), stop
    assert all(c["object"] == "chat.completion.chunk" for c in chunks)
    ids = {c["id"] for c in chunks}
    models = {c["model"] for c in chunks}
    createds = {c["created"] for c in chunks}
    assert ids == {"chatcmpl-stream0000000001"}
    assert models == {"gemini/gemini-2.5-flash"}
    assert len(createds) == 1 and isinstance(createds.pop(), int)

    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant"}
    assert chunks[0]["choices"][0]["finish_reason"] is None
    assert chunks[1]["choices"][0]["delta"] == {"content": "Hi there!"}
    assert chunks[1]["choices"][0]["finish_reason"] is None
    assert chunks[2]["choices"][0]["delta"] == {}
    assert chunks[2]["choices"][0]["finish_reason"] == "stop"

    reassembled = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert reassembled == "Hi there!"


async def test_stream_long_content_splits_into_le_512_char_chunks(monkeypatch):
    _pass_auth(monkeypatch)
    content = "".join(str(i % 10) for i in range(1300))  # 1300 chars, deterministic
    _stub_generation(monkeypatch, result=content)

    async with _client() as client:
        resp = await client.post(
            "/v1/chat/completions",
            headers=_AUTH_HEADERS,
            json={"messages": [{"role": "user", "content": "hi"}], "stream": True},
        )

    assert resp.status_code == 200
    chunks = _parse_sse_chunks(resp.text)
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant"}
    assert chunks[-1]["choices"][0]["delta"] == {}
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"

    content_pieces = [c["choices"][0]["delta"]["content"] for c in chunks[1:-1]]
    assert len(content_pieces) == 3  # ceil(1300 / 512)
    assert all(len(piece) <= 512 for piece in content_pieces)
    assert "".join(content_pieces) == content


async def test_stream_json_schema_content_reassembles_to_json_string(monkeypatch):
    _pass_auth(monkeypatch)
    parsed = {"temp": 72, "unit": "F"}
    _stub_generation(monkeypatch, result=parsed, schema_name="Weather")
    schema = {"type": "object", "properties": {"temp": {"type": "integer"}}, "required": ["temp"]}

    async with _client() as client:
        resp = await client.post(
            "/v1/chat/completions",
            headers=_AUTH_HEADERS,
            json={
                "messages": [{"role": "user", "content": "weather?"}],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "Weather", "schema": schema},
                },
                "stream": True,
            },
        )

    assert resp.status_code == 200
    chunks = _parse_sse_chunks(resp.text)
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant"}
    assert chunks[-1]["choices"][0]["delta"] == {}
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"

    content_pieces = [c["choices"][0]["delta"]["content"] for c in chunks[1:-1]]
    reassembled = "".join(content_pieces)
    assert reassembled == json.dumps(parsed)
    assert json.loads(reassembled) == parsed


async def test_stream_pre_first_chunk_error_returns_plain_json_not_stream(monkeypatch):
    _pass_auth(monkeypatch)
    _raise_generation(
        monkeypatch, contract.AllModelsExhaustedError(contract.PROVIDER_EXHAUSTION_MESSAGE)
    )

    async with _client() as client:
        resp = await client.post(
            "/v1/chat/completions",
            headers=_AUTH_HEADERS,
            json={"messages": [{"role": "user", "content": "hi"}], "stream": True},
        )

    assert resp.status_code == 429
    assert resp.headers["content-type"].startswith("application/json")
    assert "text/event-stream" not in resp.headers["content-type"]
    assert resp.json() == {
        "error": {
            "type": "insufficient_quota",
            "code": "all_models_exhausted",
            "message": contract.PROVIDER_EXHAUSTION_MESSAGE,
        }
    }


async def test_stream_happy_path_carries_attribution_headers(monkeypatch):
    _pass_auth(monkeypatch)
    _stub_generation(monkeypatch, result="Hi there!", provider="gemini", model="gemini-2.5-flash")

    async with _client() as client:
        resp = await client.post(
            "/v1/chat/completions",
            headers=_AUTH_HEADERS,
            json={"messages": [{"role": "user", "content": "Hello"}], "stream": True},
        )

    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    # Provider/model attribution headers (same as non-stream path).
    assert resp.headers["X-LLM-Gateway-Provider"] == "gemini"
    assert resp.headers["X-LLM-Gateway-Model"] == "gemini-2.5-flash"
    chunks = _parse_sse_chunks(resp.text)
    assert len(chunks) == 3  # role, content, stop


async def test_stream_empty_content_stops_cleanly(monkeypatch):
    _pass_auth(monkeypatch)
    _stub_generation(monkeypatch, result="")

    async with _client() as client:
        resp = await client.post(
            "/v1/chat/completions",
            headers=_AUTH_HEADERS,
            json={"messages": [{"role": "user", "content": "hello"}], "stream": True},
        )

    assert resp.status_code == 200
    chunks = _parse_sse_chunks(resp.text)

    # Exactly 2 data events before [DONE]: role chunk + stop chunk (no content chunks).
    assert len(chunks) == 2
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant"}
    assert chunks[0]["choices"][0]["finish_reason"] is None
    assert chunks[1]["choices"][0]["delta"] == {}
    assert chunks[1]["choices"][0]["finish_reason"] == "stop"

    # Reassembled content is empty.
    reassembled = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert reassembled == ""


# ── Routing / latency / credential metadata headers (A3) ─────────────────────────
#
# Both the non-stream and fake-stream success paths surface the same
# ``X-LLM-Gateway-*`` headers off the WireGeneration outcome so a stock openai
# client can read the gateway's routing metadata off standard response headers.


async def test_metadata_headers_present_non_stream(monkeypatch):
    _pass_auth(monkeypatch)
    _stub_generation(
        monkeypatch, result="Hi!", provider="groq", model="llama-3.3-70b-versatile",
        duration_ms=123.4, fallback_rank=2, credential_id="cred-abc",
    )

    async with _client() as client:
        resp = await client.post(
            "/v1/chat/completions",
            headers=_AUTH_HEADERS,
            json={"messages": [{"role": "user", "content": "hi"}]},
        )

    assert resp.status_code == 200
    assert resp.headers["X-LLM-Gateway-Provider"] == "groq"
    assert resp.headers["X-LLM-Gateway-Model"] == "llama-3.3-70b-versatile"
    assert resp.headers["X-LLM-Gateway-Fallback-Rank"] == "2"
    assert resp.headers["X-LLM-Gateway-Duration-Ms"] == "123"  # round(123.4)
    assert resp.headers["X-LLM-Gateway-Credential"] == "cred-abc"


async def test_metadata_headers_present_stream(monkeypatch):
    _pass_auth(monkeypatch)
    _stub_generation(
        monkeypatch, result="Hi!", provider="groq", model="llama-3.3-70b-versatile",
        duration_ms=123.4, fallback_rank=2, credential_id="cred-abc",
    )

    async with _client() as client:
        resp = await client.post(
            "/v1/chat/completions",
            headers=_AUTH_HEADERS,
            json={"messages": [{"role": "user", "content": "hi"}], "stream": True},
        )

    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    # Same metadata headers as the non-stream path (set via StreamingResponse headers=).
    assert resp.headers["X-LLM-Gateway-Provider"] == "groq"
    assert resp.headers["X-LLM-Gateway-Model"] == "llama-3.3-70b-versatile"
    assert resp.headers["X-LLM-Gateway-Fallback-Rank"] == "2"
    assert resp.headers["X-LLM-Gateway-Duration-Ms"] == "123"
    assert resp.headers["X-LLM-Gateway-Credential"] == "cred-abc"


async def test_metadata_credential_and_rank_headers_absent_when_none(monkeypatch):
    # credential_id=None and fallback_rank=None -> those headers are OMITTED
    # entirely (never sent empty); Provider/Model/Duration stay present.
    _pass_auth(monkeypatch)
    _stub_generation(
        monkeypatch, result="Hi!", duration_ms=50.0, fallback_rank=None, credential_id=None,
    )

    async with _client() as client:
        resp = await client.post(
            "/v1/chat/completions",
            headers=_AUTH_HEADERS,
            json={"messages": [{"role": "user", "content": "hi"}]},
        )

    assert resp.status_code == 200
    assert "x-llm-gateway-credential" not in resp.headers
    assert "x-llm-gateway-fallback-rank" not in resp.headers
    assert resp.headers["X-LLM-Gateway-Duration-Ms"] == "50"
    assert resp.headers["X-LLM-Gateway-Provider"] == "gemini"


# ── Consumer-auth can-generate (POST /v1/chat/can-generate) ──────────────────────
#
# Distinct from the shared-secret /v1/can-generate on the native surface: same
# body + same model_pool.can_generate call, gated by the P2.1 ConsumerAuth bearer
# key so a stock openai-client consumer can pre-flight routability.


def _stub_can_generate(monkeypatch, *, result=True):
    """Install a capturing ``can_generate`` stub; return the captured kwargs dict."""
    captured: dict = {}

    async def _can(**kwargs):
        captured.update(kwargs)
        return result

    monkeypatch.setattr(model_pool, "can_generate", _can)
    return captured


async def test_can_generate_consumer_auth_true(monkeypatch):
    _pass_auth(monkeypatch)
    captured = _stub_can_generate(monkeypatch, result=True)

    async with _client() as client:
        resp = await client.post(
            "/v1/chat/can-generate",
            headers=_AUTH_HEADERS,
            json={"routing_profile": "narrative_quality"},
        )

    assert resp.status_code == 200
    assert resp.json() == {"can_generate": True}
    # routing_profile flows through; unset capability sets normalize to None.
    assert captured["routing_profile"] == "narrative_quality"
    assert captured["required_capabilities"] is None
    assert captured["preferred_capabilities"] is None


async def test_can_generate_consumer_auth_capabilities_to_sets_false(monkeypatch):
    _pass_auth(monkeypatch)
    captured = _stub_can_generate(monkeypatch, result=False)

    async with _client() as client:
        resp = await client.post(
            "/v1/chat/can-generate",
            headers=_AUTH_HEADERS,
            json={
                "required_capabilities": ["json_prompt"],
                "preferred_capabilities": ["json_schema", "json_object"],
            },
        )

    assert resp.status_code == 200
    assert resp.json() == {"can_generate": False}
    # Lists coerce to sets for the pool call.
    assert captured["required_capabilities"] == {"json_prompt"}
    assert captured["preferred_capabilities"] == {"json_schema", "json_object"}
    assert captured["routing_profile"] is None


async def test_can_generate_missing_bearer_returns_401(monkeypatch):
    _pass_auth(monkeypatch)  # stubs irrelevant: no Authorization header is sent
    _stub_can_generate(monkeypatch)

    async with _client() as client:
        resp = await client.post(
            "/v1/chat/can-generate",
            json={"routing_profile": "narrative_quality"},
        )

    assert resp.status_code == 401
