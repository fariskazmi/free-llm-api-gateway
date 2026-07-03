"""OpenAI-compatible ``POST /v1/chat/completions`` reuse surface (streaming + non-streaming).

This endpoint lets existing OpenAI-SDK callers point at the gateway with only a
base-URL + key swap. It is authenticated by the P2.1 consumer registry
(:class:`ConsumerAuth` bearer key), NOT the ``X-Gateway-Token`` shared secret
that guards ``/v1/generate`` and the admin surface.

Fidelity boundary (SECOND-CLASS PATH — read before extending)
-------------------------------------------------------------
The native ``/v1/generate`` + client-hydration path is first-class: a caller's
Pydantic class is rehydrated client-side and the engine's full validate → salvage
→ mode-ladder runs against the REAL class. This OpenAI-compat path is a
deliberate second-class shim:

* **Structural salvage only — the engine picks the mode per candidate.** A
  ``response_format=json_schema`` request passes the schema through to the engine
  (``schema_name`` + ``json_schema`` on :class:`GenerateRequest`) WITHOUT forcing
  ``structured_output_mode``. ``generate_with_metadata`` then selects the best
  structured-output mode PER CANDIDATE off that candidate's own declared
  capability — native ``json_schema`` when the model supports it, else the
  salvage ladder degrades through ``json_object`` down to ``json_prompt`` — so a
  request never hard-forces a mode a candidate hasn't declared (this matters on a
  free-tier pool where most models are ``json_prompt``-only: forcing the mode
  would burn the fallback walk on incapable candidates instead of degrading).
  Whichever mode is selected, the salvage ladder still GUARANTEES schema-SHAPED
  JSON via a server-side :class:`WireSchemaShim` whose validation is *presence of
  required top-level keys + JSON-parseable* — it does NOT run the caller's field
  types, nested-object validation, or custom validators. Authoritative
  type/validator enforcement remains the CLIENT's job: the consumer hydrates its
  own Pydantic class from the returned JSON string (the documented second-class
  boundary, unchanged — there is no client class to hydrate against
  server-side).
* **No validator salvage / never raises ``OutputValidationError`` to the caller.**
  On success the engine's parsed ``dict`` is emitted verbatim as a JSON *string*
  in ``choices[0].message.content`` (``json.dumps(parsed)``). The endpoint never
  surfaces a client-side validation failure; whatever the shim ladder accepts is
  what the caller receives.
* **Usage is ESTIMATED, not metered.** ``prompt``/``completion`` token counts are
  ``ceil(len(text) / 4)`` heuristics over the mapped prompt and the emitted
  completion string; the top-level ``"usage_estimated": true`` extension flags
  this so callers never mistake it for a billed count.
* **Provider/model pinning is unsupported.** ``model`` selects a routing *profile*
  (or ``"auto"``); it can never pin a concrete provider/model. Unknown values are
  rejected 400 rather than silently ignored.
* **``stream: true`` is FAKE streaming.** The engine has no upstream token-level
  streaming yet (a backlog item — roadmap §Backlog); the full generation is
  produced first and only then resliced into an SSE ``chat.completion.chunk``
  sequence. Time-to-first-token therefore equals total generation time — this
  exists for client/SDK compatibility (many OpenAI clients require
  ``text/event-stream`` framing when ``stream: true`` is set), not for latency.
  A failure is always detected BEFORE any chunk is emitted, so it comes back as a
  normal HTTP error status with the SAME envelope as the non-streaming path —
  never a broken/partial stream.

Callers needing exact validation, real token accounting, or provider pinning must
use the native SDK transport, not this shim.
"""

from __future__ import annotations

import json
import math
import time
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict

from llm_gateway._host import get_logger
from llm_gateway.engine.model_pool_facade import ROUTING_PROFILE_DEFAULTS, model_pool
from llm_gateway.service.consumers import Consumer, ConsumerAuth
from llm_gateway.service.handler import serve_generate
from llm_gateway.wire import GenerateRequest, WireError, WireGeneration

logger = get_logger("llm_gateway.service.openai_compat")

router = APIRouter()

# Module-level singleton so FastAPI can key dependency overrides on it in tests
# and so a single ConsumerAuth instance is reused per process.
consumer_auth = ConsumerAuth()

FEATURE_NAME = "openai_compat"

# WireError.error_type -> (HTTP status, OpenAI error `type`, OpenAI error `code`).
# AIInventoryWarmingError IS-A AllModelsExhaustedError, so it keeps the
# "insufficient_quota" family type but a distinct retryable 503 + code.
_WIRE_ERROR_MAP: dict[str, tuple[int, str, str]] = {
    "AllModelsExhaustedError": (429, "insufficient_quota", "all_models_exhausted"),
    "AIInventoryWarmingError": (503, "insufficient_quota", "inventory_warming"),
    "AIConfigurationError": (500, "server_error", "gateway_misconfigured"),
}


# ── Request model (lenient: unknown OpenAI knobs are dropped) ────────────────────


class ChatMessage(BaseModel):
    """A single OpenAI chat message. Text-only in v1 (no multimodal parts)."""

    model_config = ConfigDict(extra="ignore")

    role: str
    content: str | None = None


class ChatCompletionRequest(BaseModel):
    """OpenAI ``chat.completions`` request body.

    ``extra="ignore"`` silently drops unknown-but-safe knobs (``temperature``,
    ``top_p``, ``n``, ``stop``, ``seed``, …). The unsupported-capability fields
    (``tools``/``functions``/``function_call``) are declared explicitly so their
    PRESENCE can be detected and rejected 400 rather than silently ignored.
    """

    model_config = ConfigDict(extra="ignore")

    messages: list[ChatMessage]
    model: str = "auto"
    response_format: dict[str, Any] | None = None
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    tools: list[Any] | None = None
    functions: list[Any] | None = None
    function_call: Any = None
    stream: bool = False


class CanGenerateRequest(BaseModel):
    """Body for the consumer-auth ``POST /v1/chat/can-generate`` pre-flight probe.

    All fields optional: ``{}`` asks "can the pool serve ANY generation right
    now?". ``extra="ignore"`` drops unknown knobs for forward-compat.
    """

    model_config = ConfigDict(extra="ignore")

    required_capabilities: list[str] | None = None
    preferred_capabilities: list[str] | None = None
    routing_profile: str | None = None


# ── Mapping helpers ──────────────────────────────────────────────────────────────


def _map_messages(messages: list[ChatMessage]) -> tuple[str, str | None]:
    """Fold OpenAI messages into ``(contents, system_instruction)``.

    * ``system`` messages are concatenated in order joined by ``\\n\\n`` →
      ``system_instruction`` (``None`` when there are none).
    * ``user``/``assistant`` messages become a ``User: …`` / ``Assistant: …``
      transcript joined by ``\\n\\n`` → ``contents``. The single-turn special
      case — exactly one non-system message and it is a ``user`` turn — emits the
      bare content with NO ``User:`` prefix (the common one-shot prompt shape).
    * Other roles (e.g. ``tool``) are ignored for the transcript.
    """
    system_parts: list[str] = []
    turns: list[tuple[str, str]] = []
    for message in messages:
        content = message.content or ""
        if message.role == "system":
            system_parts.append(content)
        elif message.role in ("user", "assistant"):
            turns.append((message.role, content))
    system_instruction = "\n\n".join(system_parts) if system_parts else None

    if len(turns) == 1 and turns[0][0] == "user":
        contents = turns[0][1]
    else:
        contents = "\n\n".join(
            f"{'User' if role == 'user' else 'Assistant'}: {content}" for role, content in turns
        )
    return contents, system_instruction


def _map_response_format(rf: dict[str, Any] | None) -> tuple[str | None, dict[str, Any] | None, str | None]:
    """Map ``response_format`` → ``(structured_output_mode, json_schema, schema_name)``.

    * ``{"type": "json_object"}`` → ``("json_object", None, None)`` (mode only —
      ``json_object`` is a safe forced mode every JSON-capable model accepts).
    * ``{"type": "json_schema", "json_schema": {"name", "schema"}}`` →
      ``(None, schema, name)`` — the schema is passed through to the engine
      WITHOUT forcing a mode, so ``generate_with_metadata`` selects the best
      structured-output mode PER CANDIDATE off that candidate's own declared
      capability (native ``json_schema`` when supported, else the salvage ladder
      degrades through ``json_object`` down to ``json_prompt``) instead of
      hard-forcing ``json_schema`` on every candidate regardless of capability.
      The salvage ladder still guarantees schema-SHAPED JSON; authoritative
      type/validator enforcement is the CLIENT's job (it hydrates its own
      class).
    * absent / ``{"type": "text"}`` → all-``None``.
    """
    if not rf:
        return None, None, None
    rf_type = rf.get("type")
    if rf_type == "json_object":
        return "json_object", None, None
    if rf_type == "json_schema":
        js = rf.get("json_schema")
        if not isinstance(js, dict):
            raise HTTPException(status_code=400, detail="response_format.json_schema object is required")
        schema = js.get("schema")
        if not isinstance(schema, dict):
            raise HTTPException(
                status_code=400,
                detail="response_format.json_schema.schema (object) is required",
            )
        name = js.get("name")
        return None, schema, name if isinstance(name, str) else None
    if rf_type in (None, "text"):
        return None, None, None
    raise HTTPException(status_code=400, detail=f"unsupported response_format type: {rf_type!r}")


def _map_model(model: str) -> str | None:
    """Map ``model`` → routing profile. ``"auto"`` → ``None`` (engine picks).

    A known routing-profile name passes through as ``routing_profile``. Anything
    else is rejected 400: provider/model pinning is unsupported in v1.
    """
    if model == "auto":
        return None
    if model in ROUTING_PROFILE_DEFAULTS:
        return model
    known = ", ".join(sorted(ROUTING_PROFILE_DEFAULTS))
    raise HTTPException(
        status_code=400,
        detail=(
            f"model {model!r} is not supported: provider/model pinning is unavailable in v1. "
            f"Use 'auto' or a known routing profile ({known})."
        ),
    )


def _build_generate_request(body: ChatCompletionRequest) -> GenerateRequest:
    """Translate the OpenAI body into a gateway :class:`GenerateRequest` (or 400)."""
    if body.tools:
        raise HTTPException(status_code=400, detail="tools are not supported in v1 (no tool calling)")
    if body.functions:
        raise HTTPException(
            status_code=400, detail="functions are not supported in v1 (no function calling)"
        )
    if body.function_call is not None:
        raise HTTPException(
            status_code=400, detail="function_call is not supported in v1 (no function calling)"
        )

    routing_profile = _map_model(body.model)
    contents, system_instruction = _map_messages(body.messages)
    if not contents:
        raise HTTPException(
            status_code=400, detail="at least one user or assistant message with content is required"
        )
    structured_output_mode, json_schema, schema_name = _map_response_format(body.response_format)
    max_output_tokens = (
        body.max_completion_tokens if body.max_completion_tokens is not None else body.max_tokens
    )
    return GenerateRequest(
        contents=contents,
        schema_name=schema_name,
        json_schema=json_schema,
        structured_output_mode=structured_output_mode,
        max_output_tokens=max_output_tokens,
        routing_profile=routing_profile,
        system_instruction=system_instruction,
        feature_name=FEATURE_NAME,
    )


# ── Response shaping ─────────────────────────────────────────────────────────────


def _estimated_tokens(text: str) -> int:
    """Heuristic token estimate: ``ceil(len(text) / 4)`` (never metered)."""
    return math.ceil(len(text) / 4)


def _response_content(outcome: WireGeneration) -> str:
    """Extract the completion text for both the non-streaming body and SSE chunks.

    A schema-backed generation's parsed ``dict`` is emitted as a JSON *string*
    (``json.dumps``); a text generation passes through verbatim.
    """
    return outcome.text if outcome.text is not None else json.dumps(outcome.parsed)


def _to_openai_response(outcome: WireGeneration, request: GenerateRequest) -> dict[str, Any]:
    """Build the OpenAI ``chat.completion`` object from a successful generation.

    ``usage`` is estimated and flagged with ``usage_estimated``.
    """
    content = _response_content(outcome)
    prompt_tokens = _estimated_tokens(request.contents)
    completion_tokens = _estimated_tokens(content)
    return {
        "id": f"chatcmpl-{outcome.prompt_hash}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": f"{outcome.provider}/{outcome.model}",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
        "usage_estimated": True,
    }


# ── SSE fake-streaming ───────────────────────────────────────────────────────────
#
# FAKE STREAMING: the engine has no upstream token-level streaming (that is a
# backlog item — roadmap §Backlog). By the time `_stream_chat_completion` starts
# yielding, `serve_generate` has already run to completion, so
# time-to-first-token is equal to full generation time. This only reshapes the
# already-final text into an OpenAI-compatible SSE chunk sequence for client/SDK
# compatibility; it does not reduce latency.

_STREAM_CHUNK_CHARS = 512


def _split_content_chunks(content: str) -> list[str]:
    """Split ``content`` into ``<=512``-char pieces for ``delta.content`` chunks.

    Empty content yields zero pieces (the role chunk is followed immediately by
    the terminal ``finish_reason="stop"`` chunk).
    """
    return [
        content[i : i + _STREAM_CHUNK_CHARS] for i in range(0, len(content), _STREAM_CHUNK_CHARS)
    ]


def _chat_completion_chunk(
    chat_id: str, created: int, model: str, delta: dict[str, Any], finish_reason: str | None
) -> dict[str, Any]:
    """Build one OpenAI ``chat.completion.chunk`` object sharing id/created/model."""
    return {
        "id": chat_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }


def _sse_event(data: str) -> str:
    """Format one SSE ``data:`` frame (blank-line delimited, per the SSE spec)."""
    return f"data: {data}\n\n"


async def _stream_chat_completion(outcome: WireGeneration):
    """Fake-stream a COMPLETED generation as OpenAI ``chat.completion.chunk`` SSE events.

    Sequence: one role-only chunk (``delta={"role": "assistant"}``), then one
    chunk per ``<=512``-char content piece (``delta={"content": piece}``), then a
    terminal empty-delta chunk with ``finish_reason="stop"``, then the literal
    ``data: [DONE]`` sentinel. ``id``/``created``/``model`` are shared across every
    chunk and mirror the non-streaming ``chat.completion`` response.
    """
    content = _response_content(outcome)
    chat_id = f"chatcmpl-{outcome.prompt_hash}"
    created = int(time.time())
    model = f"{outcome.provider}/{outcome.model}"

    yield _sse_event(json.dumps(_chat_completion_chunk(chat_id, created, model, {"role": "assistant"}, None)))
    for piece in _split_content_chunks(content):
        yield _sse_event(json.dumps(_chat_completion_chunk(chat_id, created, model, {"content": piece}, None)))
    yield _sse_event(json.dumps(_chat_completion_chunk(chat_id, created, model, {}, "stop")))
    yield _sse_event("[DONE]")


def _error_envelope(outcome: WireError, response: Response) -> dict[str, Any]:
    """Map a :class:`WireError` to an OpenAI error envelope + HTTP status."""
    status, err_type, code = _WIRE_ERROR_MAP.get(
        outcome.error_type, (500, "server_error", "gateway_error")
    )
    response.status_code = status
    return {"error": {"type": err_type, "code": code, "message": outcome.message}}


def _metadata_headers(outcome: WireGeneration) -> dict[str, str]:
    """Build the ``X-LLM-Gateway-*`` routing / latency / credential response headers.

    Emitted identically on the non-streaming and fake-streaming success paths so
    a stock ``openai``-client consumer can read the gateway's differentiated
    routing metadata off standard response headers (stock SDKs ignore them):

    * ``Provider`` / ``Model`` — always present (which provider+model served).
    * ``Duration-Ms`` — always present: end-to-end latency, rounded to an int ms.
    * ``Fallback-Rank`` — the 0-based fallback position; OMITTED when ``None``.
    * ``Credential`` — the serving credential id; OMITTED entirely when ``None``
      (never sent empty).
    """
    headers = {
        "X-LLM-Gateway-Provider": outcome.provider,
        "X-LLM-Gateway-Model": outcome.model,
        "X-LLM-Gateway-Duration-Ms": str(round(outcome.duration_ms)),
    }
    if outcome.fallback_rank is not None:
        headers["X-LLM-Gateway-Fallback-Rank"] = str(outcome.fallback_rank)
    if outcome.credential_id is not None:
        headers["X-LLM-Gateway-Credential"] = outcome.credential_id
    return headers


# ── Route ────────────────────────────────────────────────────────────────────────


@router.post("/v1/chat/completions")
async def chat_completions(
    body: ChatCompletionRequest,
    response: Response,
    consumer: Consumer = Depends(consumer_auth),
) -> dict[str, Any]:
    """OpenAI-compatible chat completion, non-streaming or fake-streamed SSE.

    ``stream: true`` FAKE-streams (see module docstring): generation runs to
    completion first — the engine has no upstream token-level streaming, that is
    a backlog item (roadmap §Backlog) — so time-to-first-token equals full
    generation time; only the already-final text is resliced into an SSE
    ``chat.completion.chunk`` sequence. A failure is always detected here, BEFORE
    any chunk is emitted, so it returns the exact same JSON error envelope as the
    non-streaming path (same status code, same body) rather than a broken stream.
    """
    gen_request = _build_generate_request(body)
    outcome = await serve_generate(gen_request, consumer=consumer.name)
    if isinstance(outcome, WireError):
        logger.info(
            "openai_chat_completion_error",
            consumer_id=consumer.id,
            consumer_name=consumer.name,
            error_type=outcome.error_type,
        )
        return _error_envelope(outcome, response)

    logger.info(
        "openai_chat_completion",
        consumer_id=consumer.id,
        consumer_name=consumer.name,
        provider=outcome.provider,
        model=outcome.model,
        stream=body.stream,
    )
    if body.stream:
        return StreamingResponse(
            _stream_chat_completion(outcome),
            media_type="text/event-stream",
            headers=_metadata_headers(outcome),
        )

    for header, value in _metadata_headers(outcome).items():
        response.headers[header] = value
    return _to_openai_response(outcome, gen_request)


@router.post("/v1/chat/can-generate")
async def can_generate(
    body: CanGenerateRequest,
    consumer: Consumer = Depends(consumer_auth),
) -> dict[str, bool]:
    """Consumer-auth routability pre-flight for the OpenAI-compatible surface.

    Gated by the SAME :class:`ConsumerAuth` bearer key as
    ``/v1/chat/completions`` so a stock ``openai``-client consumer (e.g. the mgp
    adapter) can probe "can the pool serve this right now?" before spending a
    generation. Returns ``{"can_generate": bool}``.

    Deliberately NOT at ``/v1/can-generate``: that path is the shared-secret
    (``X-Gateway-Token``) native-surface probe (``service.app``) that the native
    :class:`~llm_gateway.client.transports.HTTPTransport` already calls. Because
    the openai-compat router is mounted first, a ``/v1/can-generate`` here would
    shadow it and force the native transport (which sends no consumer bearer) to
    a fail-closed ``False``. Same body + same ``model_pool.can_generate`` call,
    different auth gate — this one rides the per-consumer bearer key. ``consumer``
    is unused beyond the auth gate (the probe is tenant-agnostic).
    """
    return {
        "can_generate": await model_pool.can_generate(
            required_capabilities=set(body.required_capabilities or []) or None,
            preferred_capabilities=set(body.preferred_capabilities or []) or None,
            routing_profile=body.routing_profile,
        )
    }
