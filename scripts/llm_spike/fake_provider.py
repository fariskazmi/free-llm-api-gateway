"""Fake OpenAI-chat provider for the LLM Gateway admission spike (Gate G1).

Mimics a free-tier LLM endpoint with a hard published limit so the spike can
prove the gateway's distributed admission control never overshoots it:

  * ``POST /openai/v1/chat/completions`` — OpenAI-chat shaped. The engine builds
    this exact URL as ``GROQ_BASE_URL.rstrip('/') + '/chat/completions'`` (see
    ``ModelPool._generate_groq``), so ``GROQ_BASE_URL=http://fake-provider:9900/openai/v1``
    routes here. Enforces ``FAKE_RPM`` (sliding 60s) and ``FAKE_RPD`` (UTC day)
    per API key, in-memory; anything beyond returns ``429`` + ``retry-after``.
  * ``GET /stats`` — ``{"total", "429s", "max_rpm_observed"}`` where
    ``max_rpm_observed`` is the max count of *received* requests (allowed OR
    rejected — i.e. what the gateway actually emitted) over any trailing 60s
    window, sampled at every arrival (a sliding-window max is always attained at
    an arrival instant, so this is exact).
  * ``GET /healthz`` — readiness probe for compose/orchestration.

Single uvicorn worker => single event loop => the read-modify-write on the
shared counters below is atomic as long as it runs with no ``await`` in the
middle (it does: accounting completes before the response latency sleep).
"""

from __future__ import annotations

import asyncio
import os
import time
from collections import defaultdict, deque

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

FAKE_RPM = int(os.environ.get("FAKE_RPM", "10"))
FAKE_RPD = int(os.environ.get("FAKE_RPD", "200"))
FAKE_RETRY_AFTER = int(os.environ.get("FAKE_RETRY_AFTER", "5"))
# Response latency widens the window a lease is held, so a mid-flight SIGKILL
# has a realistic chance of leaking a permit for the reaper to reclaim.
FAKE_LATENCY_MS = int(os.environ.get("FAKE_LATENCY_MS", "2000"))
PORT = int(os.environ.get("FAKE_PROVIDER_PORT", "9900"))

_WINDOW_MS = 60_000

app = FastAPI(title="llm-spike-fake-provider")

# Per-key sliding-60s request log (allowed only — a 429 does not consume quota).
_key_rpm: dict[str, deque[float]] = defaultdict(deque)
# Per-(key, utc-day) allowed-request counter.
_key_rpd: dict[tuple[str, int], int] = defaultdict(int)
# Global log of EVERY received request (for max_rpm_observed).
_all_requests: deque[float] = deque()

_stats = {"total": 0, "429s": 0, "max_rpm_observed": 0}


def _api_key(request: Request) -> str:
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip() or "anonymous"
    return "anonymous"


def _prune(log: deque[float], now_ms: float) -> None:
    cutoff = now_ms - _WINDOW_MS
    while log and log[0] <= cutoff:
        log.popleft()


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/stats")
async def stats() -> dict[str, int]:
    return dict(_stats)


@app.post("/openai/v1/chat/completions")
async def chat_completions(request: Request) -> JSONResponse:
    now_ms = time.time() * 1000.0
    key = _api_key(request)

    # --- Global accounting for EVERY received request (no await above/below) ---
    _stats["total"] += 1
    _all_requests.append(now_ms)
    _prune(_all_requests, now_ms)
    observed = len(_all_requests)
    if observed > _stats["max_rpm_observed"]:
        _stats["max_rpm_observed"] = observed

    # --- Per-key limit decision (RPM sliding window, then RPD day counter) ---
    day = int(now_ms // 1000 // 86_400)
    rpm_log = _key_rpm[key]
    _prune(rpm_log, now_ms)
    over_rpm = len(rpm_log) >= FAKE_RPM
    over_rpd = _key_rpd[(key, day)] >= FAKE_RPD
    if over_rpm or over_rpd:
        _stats["429s"] += 1
        reason = "rpm" if over_rpm else "rpd"
        return JSONResponse(
            status_code=429,
            headers={"retry-after": str(FAKE_RETRY_AFTER)},
            content={
                "error": {
                    "message": f"rate_limit_exceeded ({reason})",
                    "type": "rate_limit_exceeded",
                    "code": "rate_limit_exceeded",
                }
            },
        )

    rpm_log.append(now_ms)
    _key_rpd[(key, day)] += 1

    if FAKE_LATENCY_MS > 0:
        await asyncio.sleep(FAKE_LATENCY_MS / 1000.0)

    return JSONResponse(
        status_code=200,
        content={
            "id": "fake-cmpl-spike",
            "object": "chat.completion",
            "created": int(now_ms // 1000),
            "model": "llama-3.3-70b-versatile",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 4, "completion_tokens": 1, "total_tokens": 5},
        },
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=PORT, log_level="warning")
