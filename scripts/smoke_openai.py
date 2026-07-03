#!/usr/bin/env python3
"""Standalone stock-`openai`-client smoke test for a running gateway.

This is the reuse-acceptance probe: it drives a LIVE gateway with the OFFICIAL
`openai` SDK (a base_url + minted-key swap and NOTHING else) to prove any app can
consume the gateway with no gateway-specific client code. It imports ONLY the
stdlib + `openai` + `httpx` — never the `llm_gateway` package — so it exercises
exactly the surface a third-party consumer sees.

    pip install openai httpx
    LLM_GATEWAY_URL=http://localhost:8200 \
    LLM_GATEWAY_CONSUMER_KEY=lgw_xxx \
        python scripts/smoke_openai.py

It runs three transport modes through the stock client:
  1. a non-streaming chat completion,
  2. a streaming (stream=True) completion, reassembled from SSE chunks,
  3. a response_format={"type":"json_schema", ...} completion,
and for each prints the provider / model / fallback-rank / latency the gateway
returns on its X-LLM-Gateway-* response headers plus the measured per-call
latency.

Exit code:
  * 0  — every mode satisfied the TRANSPORT contract (HTTP 200, provider+model
         attribution headers present, a completion string returned). Free-tier
         model-output quirks (empty text, fenced/invalid JSON) are reported as
         WARN, not failure — the transport contract is what is under test here,
         not any given free model's output quality.
  * 1  — a transport/contract failure (non-2xx, missing attribution headers, an
         SDK transport error, or missing configuration).
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any

try:
    import openai
except ImportError:  # pragma: no cover - operator guidance
    print("FATAL: the `openai` package is not installed. Run: pip install openai httpx")
    sys.exit(1)


# ── Config ───────────────────────────────────────────────────────────────────

BASE_URL = os.environ.get("LLM_GATEWAY_URL", "").rstrip("/")
CONSUMER_KEY = os.environ.get("LLM_GATEWAY_CONSUMER_KEY", "")

GATEWAY_HEADER_KEYS = (
    ("provider", "x-llm-gateway-provider"),
    ("model", "x-llm-gateway-model"),
    ("fallback_rank", "x-llm-gateway-fallback-rank"),
    ("duration_ms", "x-llm-gateway-duration-ms"),
    ("credential", "x-llm-gateway-credential"),
)


class SmokeFailure(Exception):
    """A transport/contract violation — distinct from a model-quality WARN."""


# ── Helpers ──────────────────────────────────────────────────────────────────


def _gateway_headers(headers: Any) -> dict[str, str | None]:
    """Pull the X-LLM-Gateway-* attribution off an httpx.Headers (case-insensitive)."""
    return {label: headers.get(key) for label, key in GATEWAY_HEADER_KEYS}


def _require_attribution(mode: str, attribution: dict[str, str | None]) -> None:
    """A successful generation MUST carry provider + model attribution headers."""
    missing = [k for k in ("provider", "model") if not attribution.get(k)]
    if missing:
        raise SmokeFailure(
            f"[{mode}] missing gateway attribution header(s): {', '.join(missing)} "
            f"(got headers: {attribution})"
        )


def _print_attribution(mode: str, attribution: dict[str, str | None], latency_ms: float) -> None:
    provider = attribution.get("provider")
    model = attribution.get("model")
    rank = attribution.get("fallback_rank")
    gw_ms = attribution.get("duration_ms")
    cred = attribution.get("credential")
    detail = f"provider={provider} model={model}"
    if rank is not None:
        detail += f" fallback_rank={rank}"
    if gw_ms is not None:
        detail += f" gateway_ms={gw_ms}"
    if cred is not None:
        detail += f" credential={cred}"
    print(f"  {detail}")
    print(f"  client_latency_ms={latency_ms:.0f}")


def _warn_or_ok(mode: str, ok: bool, message: str) -> int:
    """Report a soft (model-quality) check. Returns the WARN count (0 or 1)."""
    if ok:
        print(f"  content check: OK — {message}")
        return 0
    print(f"  content check: WARN — {message} (model-output quirk; transport still PASS)")
    return 1


# ── Modes ────────────────────────────────────────────────────────────────────


def run_non_stream(client: "openai.OpenAI") -> int:
    print("\n[1/3] non-streaming chat completion")
    started = time.monotonic()
    raw = client.chat.completions.with_raw_response.create(
        model="auto",
        messages=[{"role": "user", "content": "Reply with a short friendly greeting."}],
    )
    latency_ms = (time.monotonic() - started) * 1000
    if raw.status_code != 200:
        raise SmokeFailure(f"[non-stream] expected HTTP 200, got {raw.status_code}: {raw.text[:300]}")
    attribution = _gateway_headers(raw.headers)
    _require_attribution("non-stream", attribution)
    completion = raw.parse()
    content = completion.choices[0].message.content
    if content is None:
        raise SmokeFailure("[non-stream] choices[0].message.content is absent (no completion string)")
    _print_attribution("non-stream", attribution, latency_ms)
    warns = _warn_or_ok(
        "non-stream",
        bool(content.strip()),
        f"got {len(content)} chars: {content.strip()[:80]!r}",
    )
    print("  RESULT: PASS")
    return warns


def run_stream(client: "openai.OpenAI") -> int:
    print("\n[2/3] streaming (stream=True) chat completion")
    started = time.monotonic()
    raw = client.chat.completions.with_raw_response.create(
        model="auto",
        messages=[{"role": "user", "content": "Count from one to five in words."}],
        stream=True,
    )
    if raw.status_code != 200:
        raise SmokeFailure(f"[stream] expected HTTP 200, got {raw.status_code}: {raw.text[:300]}")
    attribution = _gateway_headers(raw.headers)
    _require_attribution("stream", attribution)
    stream = raw.parse()
    pieces: list[str] = []
    roles: list[str] = []
    finish_reasons: list[str | None] = []
    chunk_count = 0
    for chunk in stream:
        chunk_count += 1
        if chunk.object != "chat.completion.chunk":
            raise SmokeFailure(f"[stream] unexpected chunk object: {chunk.object!r}")
        delta = chunk.choices[0].delta
        if getattr(delta, "role", None):
            roles.append(delta.role)
        if getattr(delta, "content", None):
            pieces.append(delta.content)
        finish_reasons.append(chunk.choices[0].finish_reason)
    latency_ms = (time.monotonic() - started) * 1000
    if chunk_count == 0:
        raise SmokeFailure("[stream] no SSE chunks received")
    if finish_reasons[-1] != "stop":
        raise SmokeFailure(f"[stream] terminal chunk finish_reason != 'stop' (got {finish_reasons[-1]!r})")
    reassembled = "".join(pieces)
    _print_attribution("stream", attribution, latency_ms)
    print(f"  chunks={chunk_count} roles={roles}")
    warns = _warn_or_ok(
        "stream",
        bool(reassembled.strip()),
        f"reassembled {len(reassembled)} chars: {reassembled.strip()[:80]!r}",
    )
    print("  RESULT: PASS")
    return warns


def run_json_schema(client: "openai.OpenAI") -> int:
    print("\n[3/3] response_format=json_schema chat completion")
    schema = {
        "type": "object",
        "properties": {
            "city": {"type": "string"},
            "temperature_c": {"type": "number"},
        },
        "required": ["city", "temperature_c"],
        "additionalProperties": False,
    }
    response_format = {
        "type": "json_schema",
        "json_schema": {"name": "WeatherReport", "schema": schema, "strict": True},
    }
    started = time.monotonic()
    raw = client.chat.completions.with_raw_response.create(
        model="auto",
        messages=[
            {
                "role": "user",
                "content": "Give the current weather for Paris as JSON with keys city and temperature_c.",
            }
        ],
        response_format=response_format,
    )
    latency_ms = (time.monotonic() - started) * 1000
    if raw.status_code != 200:
        raise SmokeFailure(f"[json_schema] expected HTTP 200, got {raw.status_code}: {raw.text[:300]}")
    attribution = _gateway_headers(raw.headers)
    _require_attribution("json_schema", attribution)
    completion = raw.parse()
    content = completion.choices[0].message.content
    if content is None:
        raise SmokeFailure("[json_schema] choices[0].message.content is absent")
    _print_attribution("json_schema", attribution, latency_ms)

    # Transport PASSED (200 + attribution + a content string). Whether the free
    # model emitted clean, schema-shaped JSON is a model-quality WARN, not a
    # transport failure: strip a ```json fence and try to parse.
    stripped = content.strip()
    unfenced = stripped
    if unfenced.startswith("```"):
        unfenced = unfenced.split("\n", 1)[-1] if "\n" in unfenced else unfenced
        unfenced = unfenced.removeprefix("json").strip()
        if unfenced.endswith("```"):
            unfenced = unfenced[: -3].strip()
    try:
        parsed = json.loads(unfenced)
        has_keys = isinstance(parsed, dict) and {"city", "temperature_c"} <= set(parsed)
        warns = _warn_or_ok(
            "json_schema",
            has_keys,
            f"parsed JSON object with keys {sorted(parsed)}" if isinstance(parsed, dict)
            else f"parsed JSON but not an object: {type(parsed).__name__}",
        )
    except (json.JSONDecodeError, ValueError):
        warns = _warn_or_ok(
            "json_schema",
            False,
            f"content was not parseable JSON: {stripped[:80]!r}",
        )
    print("  RESULT: PASS")
    return warns


# ── Main ─────────────────────────────────────────────────────────────────────


def main() -> int:
    if not BASE_URL or not CONSUMER_KEY:
        print(
            "FATAL: set LLM_GATEWAY_URL (e.g. http://localhost:8200) and "
            "LLM_GATEWAY_CONSUMER_KEY (a minted lgw_ key) in the environment."
        )
        return 1

    print("stock-openai reuse smoke")
    print(f"  base_url={BASE_URL}/v1")
    print(f"  openai=={getattr(openai, '__version__', '?')}")

    # A stock client — the ONLY gateway-specific inputs are base_url + api_key.
    client = openai.OpenAI(
        base_url=f"{BASE_URL}/v1",
        api_key=CONSUMER_KEY,
        max_retries=1,
        timeout=90.0,
    )

    modes = (run_non_stream, run_stream, run_json_schema)
    total_warns = 0
    try:
        for mode in modes:
            total_warns += mode(client)
    except SmokeFailure as exc:
        print(f"\nFAIL (transport/contract): {exc}")
        return 1
    except openai.APIStatusError as exc:
        print(f"\nFAIL (gateway returned {exc.status_code}): {getattr(exc, 'message', exc)}")
        return 1
    except openai.APIError as exc:
        # Transport-level failure (connection/timeout/protocol) — the gateway did
        # not round-trip. This is a real FAIL (not a model-quality WARN).
        print(f"\nFAIL (openai transport error): {type(exc).__name__}: {exc}")
        return 1
    finally:
        client.close()

    print("\n" + "=" * 60)
    print(f"ACCEPTANCE: all 3 transport modes PASS ({total_warns} model-quality WARN(s))")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
