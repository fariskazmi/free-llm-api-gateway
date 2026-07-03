"""Admission-spike load generator — one replica (Gate G1).

Builds a golden-style single-candidate ``ModelPool`` in shared admission mode
with exactly one certified/free ``groq`` record pointed (via ``GROQ_BASE_URL``)
at the fake provider, then fires ``generate()`` at ``RATE_RPS`` for
``SOAK_SECONDS``. Three such replicas share one Redis, so the distributed
RateBucket + LeaseManager are the only thing standing between 3×offered-load and
a provider ban — which is exactly what the spike stresses.

Registry/durable-state loads are replaced with no-ops and records are installed
directly (the sanctioned golden-conftest pattern, tests/golden/
conftest.py + factories.py) so the pool never makes a discovery/certification
network call; the record construction below is copied inline from
``factories.build_certified_record`` (scripts must not import from tests/).

The lazily-built ``AdmissionController.admit`` is wrapped to record per-call
latency + decision — that is the §9.3 "did leases behave / starve?" evidence.
Exits 0 when the soak completes; a mid-run ``docker kill`` (SIGKILL) simply ends
the process, leaving any held lease for the TTL reaper.
"""

from __future__ import annotations

import asyncio
import logging
import os
import socket
import time

from llm_gateway.engine import model_pool_facade as facade
from llm_gateway.engine.model_registry import (
    AvailabilityStatus,
    CertificationStatus,
    FreeStatus,
    ProviderModelRecord,
)
from llm_gateway.settings import gateway_settings as settings

PROVIDER = "groq"
# Model id is env-overridable so the real-key gate (G2) can point at a currently
# valid cheap instant model (e.g. llama-3.1-8b-instant) without touching code;
# G1/drill keep the historical default.
MODEL_ID = os.environ.get("SPIKE_MODEL_ID") or "llama-3.3-70b-versatile"
REPLICA_ID = os.environ.get("REPLICA_ID") or socket.gethostname()
SOAK_SECONDS = float(os.environ.get("SOAK_SECONDS", "300"))
RATE_RPS = float(os.environ.get("RATE_RPS", "1"))
# Bound the HTTP read below the 30s lease TTL so a stuck request can never
# outlive its own permit (defensive; the fake responds in ~FAKE_LATENCY_MS).
REQUEST_TIMEOUT_SECONDS = float(os.environ.get("REQUEST_TIMEOUT_SECONDS", "20"))
# Optional tiny output cap: the G2 real-key run passes 16 so token spend against
# the live provider stays trivial. Unset (None) in G1/drill so the generate()
# call is byte-for-byte unchanged there.
_max_out_raw = os.environ.get("SPIKE_MAX_OUTPUT_TOKENS")
MAX_OUTPUT_TOKENS = int(_max_out_raw) if _max_out_raw else None
# Trivial prompt (overridable); the spike measures admission, not model quality.
PROMPT = os.environ.get("SPIKE_PROMPT") or "ping from admission spike"


def _install_admission_marker_logging() -> None:
    """Route the admission controller's fail-closed (WARNING) and recovery
    (INFO) markers to stderr with a dedicated handler, independent of whatever
    app/structlog config import side effects leave in place. The fail-closed
    drill greps container logs for BOTH transitions; the INFO recovery line is
    otherwise below the default last-resort (WARNING-only) threshold and would
    be invisible. Isolated + propagate=False so exactly one line is emitted per
    marker and no other logger's verbosity changes (G1/G2 stay quiet — the
    controller only logs these when Redis actually drops)."""
    adm = logging.getLogger("llm_gateway.admission.controller")
    adm.setLevel(logging.INFO)
    if not any(getattr(h, "_spike_marker", False) for h in adm.handlers):
        handler = logging.StreamHandler()
        handler.setLevel(logging.INFO)
        handler.setFormatter(logging.Formatter("%(levelname)s %(name)s %(message)s"))
        handler._spike_marker = True  # type: ignore[attr-defined]
        adm.addHandler(handler)
    adm.propagate = False
    # Key-safety: never let the HTTP client stack log request details (the G2
    # run carries a real GROQ_API_KEY in the Authorization header). Pin these to
    # WARNING regardless of any app/structlog import side effect.
    for noisy in ("httpx", "httpcore", "openai", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def log(msg: str) -> None:
    print(f"[{REPLICA_ID}] {msg}", flush=True)


def _short(text: str, limit: int = 160) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit] + "…"


def build_certified_record() -> ProviderModelRecord:
    """Inline copy of factories.build_certified_record: a certified, explicit-free,
    fully JSON-capable record that routes under AI_REQUIRE_VERIFIED_FREE=True with
    no durable state loaded."""
    now = time.time()
    return ProviderModelRecord(
        provider=PROVIDER,
        model_id=MODEL_ID,
        display_name=MODEL_ID,
        capabilities={"text", "json", "json_prompt", "json_object", "json_schema"},
        context_window=128000,
        free_status=FreeStatus.EXPLICIT_FREE,
        free_reason="llm-spike: explicit-free certified record",
        source="api",
        last_seen_at=now,
        native_response_formats={"json_object", "json_schema"},
        availability_status=AvailabilityStatus.AVAILABLE,
        certification_status=CertificationStatus.CERTIFIED,
        certified_at=now,
        last_success_at=now,
    )


async def _noop(*_args, **_kwargs) -> None:
    return None


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    idx = int(round((pct / 100.0) * (len(sorted_values) - 1)))
    idx = max(0, min(len(sorted_values) - 1, idx))
    return sorted_values[idx]


async def main() -> None:
    _install_admission_marker_logging()
    # NB: never log GROQ_API_KEY. base_url/model/limits are safe to print.
    log(
        f"boot mode={settings.AI_ADMISSION_MODE} model={MODEL_ID} "
        f"rate_limits={settings.AI_PROVIDER_RATE_LIMITS!r} "
        f"safety={settings.AI_RATE_LIMIT_SAFETY_FACTOR} "
        f"concurrency_limits={settings.AI_PROVIDER_CONCURRENCY_LIMITS!r} "
        f"max_out={MAX_OUTPUT_TOKENS} soak={SOAK_SECONDS}s rate_rps={RATE_RPS} "
        f"base_url={settings.GROQ_BASE_URL}"
    )
    if settings.AI_ADMISSION_MODE != "shared":
        log("FATAL: AI_ADMISSION_MODE must be 'shared' for this spike")
        raise SystemExit(1)

    pool = facade.ModelPool()
    # Golden pattern: no discovery/certification network loads; records installed
    # directly so exactly one groq candidate exists.
    pool._ensure_registry_loaded = _noop  # type: ignore[method-assign]
    pool._load_provider_state = _noop  # type: ignore[method-assign]
    pool.set_dynamic_records(PROVIDER, [build_certified_record()])

    # Force the lazy controller to build (binds the real host Redis) and wrap
    # admit() for latency + decision telemetry.
    controller = pool._admission
    orig_admit = controller.admit
    admit_latencies_ms: list[float] = []
    admit_counts = {"allowed": 0, "denied_rate": 0, "denied_lease": 0, "denied_other": 0}

    async def timed_admit(provider: str, credential_id: str | None):
        started = time.perf_counter()
        admission = await orig_admit(provider, credential_id)
        admit_latencies_ms.append((time.perf_counter() - started) * 1000.0)
        if admission.allowed:
            admit_counts["allowed"] += 1
        elif admission.reason.startswith("rate"):
            admit_counts["denied_rate"] += 1
        elif "lease" in admission.reason:
            admit_counts["denied_lease"] += 1
        else:
            admit_counts["denied_other"] += 1
        return admission

    controller.admit = timed_admit  # type: ignore[method-assign]

    gen = {"allowed": 0, "exhausted": 0, "error": 0}
    tasks: set[asyncio.Task] = set()

    gen_kwargs: dict = {
        "response_schema": None,
        "feature_name": "llm_spike",
        "timeout_seconds": REQUEST_TIMEOUT_SECONDS,
    }
    if MAX_OUTPUT_TOKENS is not None:
        gen_kwargs["max_output_tokens"] = MAX_OUTPUT_TOKENS

    async def one_attempt(seq: int) -> None:
        started = time.perf_counter()
        try:
            result = await pool.generate(PROMPT, **gen_kwargs)
            gen["allowed"] += 1
            log(
                f"GEN #{seq} outcome=allowed "
                f"dur_ms={(time.perf_counter() - started) * 1000:.0f} result={result!r}"
            )
        except Exception as exc:  # noqa: BLE001 - spike telemetry, classify all
            name = type(exc).__name__
            if "AllModelsExhausted" in name:
                gen["exhausted"] += 1
                log(f"GEN #{seq} outcome=exhausted ({_short(str(exc))})")
            else:
                gen["error"] += 1
                log(f"GEN #{seq} outcome=error {name}: {_short(str(exc))}")

    interval = 1.0 / RATE_RPS if RATE_RPS > 0 else 1.0
    deadline = time.perf_counter() + SOAK_SECONDS
    next_tick = time.perf_counter()
    seq = 0
    while time.perf_counter() < deadline:
        seq += 1
        task = asyncio.create_task(one_attempt(seq))
        tasks.add(task)
        task.add_done_callback(tasks.discard)
        next_tick += interval
        sleep_for = next_tick - time.perf_counter()
        if sleep_for > 0:
            await asyncio.sleep(sleep_for)

    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)

    ordered = sorted(admit_latencies_ms)
    log(
        "SUMMARY "
        + " ".join(
            [
                f"attempts={seq}",
                f"gen_allowed={gen['allowed']}",
                f"gen_exhausted={gen['exhausted']}",
                f"gen_error={gen['error']}",
                f"admit_allowed={admit_counts['allowed']}",
                f"admit_denied_rate={admit_counts['denied_rate']}",
                f"admit_denied_lease={admit_counts['denied_lease']}",
                f"admit_denied_other={admit_counts['denied_other']}",
                f"admit_n={len(ordered)}",
                f"admit_p50_ms={_percentile(ordered, 50):.2f}",
                f"admit_p95_ms={_percentile(ordered, 95):.2f}",
                f"admit_max_ms={(ordered[-1] if ordered else 0.0):.2f}",
            ]
        )
    )


if __name__ == "__main__":
    asyncio.run(main())
