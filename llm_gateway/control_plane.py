"""Scale-1 control plane for the llm-gateway.

The discovery / certification jobs must NOT run per request-tier replica: N
replicas each probing the same free keys is N x real traffic and gets the keys
banned. This process is leader-elected via a Redis lock so that even under an
accidental ``scale>1`` only one instance runs the jobs; the rest sleep-retry.

On becoming leader it (a) reconciles Redis provider-state from Postgres, and
(b) runs a one-time bootstrap audit when the model inventory is missing. It then
runs the periodic jobs on their cadence, persisting each job's next-run
timestamp in Redis so a restart does not re-probe (which would re-ban keys).

The job bodies are ported (not re-imported) from the Celery task modules
``src.workers.tasks.model_registry_refresh`` — minus the Celery decorators — so
this file depends only on the engine + ``_host`` seam. That extraction boundary
(tests/llm_gateway/test_boundaries.py) is why the periodic scraper-tier retailer
``check_circuit_breakers`` sweep is NOT run here: it is a host/scraper concern
that needs ``src.core`` / ``src.models`` / ``src.services`` / ``src.workers``
imports the standalone gateway must not carry, and the gateway's own admission
circuit breaker (admission/breaker.py) is Redis-TTL based and self-expiring, so
it needs no periodic sweep. It stays on Celery beat.

Run with ``python -m llm_gateway.control_plane``.
"""

from __future__ import annotations

import asyncio
import contextlib
import signal
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from llm_gateway._host import get_logger, redis_client
from llm_gateway.engine import inventory_readiness
from llm_gateway.engine.model_pool_facade import model_pool
from llm_gateway.engine.model_registry import model_registry
from llm_gateway.engine.provider_state import load_provider_state_snapshots
from llm_gateway.settings import gateway_settings

logger = get_logger("llm_gateway.control_plane")

LEADER_LOCK_KEY = "ai:adm:leader"
NEXT_RUN_KEY_TEMPLATE = "ai:adm:next_run:{job}"

# Atomic compare-and-{expire,delete}: only mutate the leader lock when it still
# holds *our* token, so a renew/release can never stomp another instance that
# acquired the lock after ours expired. Mirrors the scraper-lock CAS pattern in
# src.workers.spider.crawl_facade.
_RENEW_LEADERSHIP_LUA = (
    "if redis.call('get', KEYS[1]) == ARGV[1] then "
    "return redis.call('expire', KEYS[1], ARGV[2]) "
    "else return 0 end"
)
_RELEASE_LEADERSHIP_LUA = (
    "if redis.call('get', KEYS[1]) == ARGV[1] then "
    "return redis.call('del', KEYS[1]) "
    "else return 0 end"
)


@dataclass(frozen=True)
class Job:
    """A periodic control-plane job and its cadence."""

    name: str
    interval_seconds: float
    run: Callable[[], Awaitable[object]]


# ── Leadership ──────────────────────────────────────────────────────────────


async def _renew_leadership(client, *, key: str, token: str, ttl: int) -> bool:
    """Atomically refresh the lock's TTL iff we still hold it (own-token CAS).

    Returns True iff the renewal succeeded (we still held the lock).
    """
    renewed = await client.eval(_RENEW_LEADERSHIP_LUA, 1, key, token, str(int(ttl)))
    return bool(renewed)


async def acquire_or_renew_leadership(client, *, key: str, token: str, ttl: int) -> bool:
    """Acquire the leader lock if free, else renew it iff we already hold it.

    Returns True iff this instance holds leadership afterwards.
    """
    acquired = await client.set(key, token, nx=True, ex=ttl)
    if acquired:
        return True
    return await _renew_leadership(client, key=key, token=token, ttl=ttl)


async def _leadership_renewal_loop(
    client, *, key: str, token: str, ttl: int, tick: float, leadership_lost: asyncio.Event
) -> None:
    """Keep the leader lock's TTL alive on its own independent cadence for as
    long as we hold leadership -- NOT gated on the job loop.

    Without this, renewal only happens once per main-loop iteration; a job
    slower than `ttl` blocks that loop and lets the lock expire mid-job, so a
    second instance can acquire leadership and double-run jobs (the exact
    hazard leader election exists to prevent).

    Mirrors admission/leases.py LeaseManager.holding()'s background renewal
    loop:
    - A transient exception (e.g. a momentary Redis error) is logged and the
      loop retries next tick -- one blip must not end protection for a
      still-live leader. The lock's own TTL is the fallback safety net if
      failures persist.
    - `_renew_leadership` returning False means the lock is confirmed lost
      (expired, reaped, or stolen by another instance) -- further renews are
      doomed by construction, so this logs a warning, sets
      `leadership_lost`, and stops for good. The caller (main loop / job
      loop) checks the event to demote gracefully between jobs and cancels
      this task.
    """
    while True:
        await asyncio.sleep(tick)
        try:
            renewed = await _renew_leadership(client, key=key, token=token, ttl=ttl)
        except Exception as exc:
            logger.warning("control_plane_renewal_transient_error", token=token, error=str(exc))
            continue
        if not renewed:
            logger.warning("control_plane_leadership_lost_during_renewal", token=token)
            leadership_lost.set()
            return


async def release_leadership(client, *, key: str, token: str) -> None:
    """Release the leader lock iff we still hold it (best-effort)."""
    with contextlib.suppress(Exception):
        await client.eval(_RELEASE_LEADERSHIP_LUA, 1, key, token)


# ── Job scheduling (Redis-persisted next-run) ───────────────────────────────


async def _get_next_run(client, job_name: str) -> float | None:
    raw = await client.get(NEXT_RUN_KEY_TEMPLATE.format(job=job_name))
    if raw is None:
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


async def _set_next_run(client, job_name: str, when: float) -> None:
    await client.set(NEXT_RUN_KEY_TEMPLATE.format(job=job_name), repr(when))


async def run_due_jobs(
    client,
    jobs: list[Job],
    *,
    now: float,
    leadership_lost: asyncio.Event | None = None,
) -> None:
    """Run every job whose persisted next-run is due.

    A job with no persisted next-run is *deferred* one interval rather than run
    immediately: startup already primes the pool (reconcile + bootstrap), so an
    immediate periodic run would just re-probe the keys. next-run is advanced
    *before* the job runs so a long job is not re-triggered and a crash mid-job
    does not cause an immediate re-probe on restart.

    If `leadership_lost` fires (set by the independent `_leadership_renewal_loop`
    task once it confirms the lock is gone) the loop stops before starting the
    next job: a different instance may already be leader now, so this one must
    not also run -- or even reschedule -- the remaining due jobs this cycle.
    """
    for job in jobs:
        if leadership_lost is not None and leadership_lost.is_set():
            return
        next_run = await _get_next_run(client, job.name)
        if next_run is None:
            await _set_next_run(client, job.name, now + job.interval_seconds)
            continue
        if next_run > now:
            continue
        await _set_next_run(client, job.name, now + job.interval_seconds)
        try:
            await job.run()
        except Exception as exc:
            logger.warning("control_plane_job_failed", job=job.name, error=str(exc))


async def run_leader_iteration(
    client, *, key: str, token: str, ttl: int, jobs: list[Job], now: float | None = None
) -> bool:
    """One control loop tick: hold/renew leadership, and run due jobs iff leader."""
    now = time.time() if now is None else now
    is_leader = await acquire_or_renew_leadership(client, key=key, token=token, ttl=ttl)
    if is_leader:
        await run_due_jobs(client, jobs, now=now)
    return is_leader


# ── Jobs (ported from src.workers.tasks.model_registry_refresh, engine-only) ──


async def _refresh_registry() -> dict:
    """Refresh the model registry from provider APIs and apply it to the pool."""
    results = await model_registry.refresh_all()
    for provider, records in results.items():
        if records:
            model_pool.set_dynamic_records(provider, records)
    summary = {provider: len(records) for provider, records in results.items()}
    logger.info("control_plane_registry_refresh_completed", providers=summary)
    return {"status": "completed", "model_counts": summary}


async def _certify(*, full: bool) -> dict:
    """Run bounded provider/model certification probes."""
    result = await model_pool.certify_provider_models(
        provider=None, credential_id=None, full=full, limit=None
    )
    logger.info(
        "control_plane_certification_completed",
        full=full,
        result_count=len(result.get("results") or []),
    )
    return result


async def _bootstrap_audit(*, full: bool) -> dict:
    """Refresh inventory then run a bounded certification audit, driving the
    readiness gate warming -> ready.

    ``full=True`` (startup, empty inventory) certifies up to
    AI_CERTIFICATION_FULL_MAX_MODELS; ``full=False`` (periodic refresh) certifies
    the top-N routes per provider — enough to keep the pool routable without
    re-probing every model. A bare refresh would leave every model *uncertified*
    (and unroutable under AI_REQUIRE_VERIFIED_FREE), so the periodic refresh runs
    this warming->refresh->bounded-certify->ready flow, mirroring the Celery
    ``refresh_model_registry`` task.
    """
    warming = inventory_readiness.AI_PROVIDER_INVENTORY_WARMING_MESSAGE
    await inventory_readiness.set_ai_inventory_bootstrap_status(
        state="warming", phase="running", message=warming
    )
    try:
        refresh_result = await _refresh_registry()
        await inventory_readiness.set_ai_inventory_bootstrap_status(
            state="warming", phase="certifying", message=warming
        )
        audit_result = await _certify(full=full)
    except Exception as exc:
        await inventory_readiness.set_ai_inventory_bootstrap_status(
            state="error",
            phase="failed",
            message="AI provider inventory bootstrap failed.",
            error=str(exc),
        )
        raise
    await inventory_readiness.set_ai_inventory_bootstrap_status(
        state="ready", phase="completed", message="AI provider inventory is ready."
    )
    logger.info(
        "control_plane_bootstrap_audit_completed",
        refresh_status=refresh_result.get("status"),
        audit_status=audit_result.get("status"),
    )
    return {"status": "completed", "refresh": refresh_result, "audit": audit_result}


def build_jobs() -> list[Job]:
    """The periodic control-plane jobs, mirroring the Celery beat cadence:
    ``model-registry-refresh`` (every AI_MODEL_REGISTRY_REFRESH_HOURS) and
    ``model-certification-periodic`` (every 6h)."""
    refresh_hours = max(1, gateway_settings.AI_MODEL_REGISTRY_REFRESH_HOURS)
    return [
        Job("registry_refresh", refresh_hours * 3600.0, lambda: _bootstrap_audit(full=False)),
        Job("certification", 6 * 3600.0, lambda: _certify(full=False)),
    ]


async def _inventory_missing() -> bool:
    """Return whether the model registry has no usable records (local or Redis).

    Mirrors src.core.ai_inventory_bootstrap._inventory_exists.
    """
    if model_registry.get_records():
        return False
    with contextlib.suppress(Exception):
        await model_registry.load_from_redis()
    return not model_registry.get_records()


async def on_become_leader() -> None:
    """Startup work that must run exactly once per leadership acquisition."""
    # (a) Reconcile Redis provider-state from Postgres (source of truth).
    try:
        snapshots = await load_provider_state_snapshots(redis_client, logger=logger)
        logger.info("control_plane_reconcile_completed", snapshots=len(snapshots))
    except Exception as exc:
        logger.warning("control_plane_reconcile_failed", error=str(exc))

    # (b) Full bootstrap audit only when inventory is missing.
    if not gateway_settings.AI_MODEL_REGISTRY_ENABLED:
        return
    try:
        if await _inventory_missing():
            logger.info("control_plane_bootstrap_starting")
            await _bootstrap_audit(full=True)
            logger.info("control_plane_bootstrap_completed")
    except Exception as exc:
        logger.warning("control_plane_bootstrap_failed", error=str(exc))


# ── Loop ────────────────────────────────────────────────────────────────────


def _install_signal_handlers(stop: asyncio.Event) -> None:
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, stop.set)
        except (NotImplementedError, RuntimeError):  # pragma: no cover
            signal.signal(sig, lambda *_a: stop.set())


async def _sleep_or_stop(stop: asyncio.Event, seconds: float) -> None:
    with contextlib.suppress(asyncio.TimeoutError):
        await asyncio.wait_for(stop.wait(), timeout=seconds)


async def _cancel_renewal_task(task: asyncio.Task | None) -> None:
    """Cancel the background renewal task (if any) and await it, swallowing
    the expected CancelledError -- mirrors admission/leases.py's teardown."""
    if task is None:
        return
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task


async def main() -> None:
    stop = asyncio.Event()
    _install_signal_handlers(stop)

    token = uuid.uuid4().hex
    ttl = max(3, gateway_settings.LLM_GATEWAY_CONTROL_LOCK_TTL_SECONDS)
    tick = max(1.0, ttl / 3)  # renew at TTL/3
    jobs = build_jobs()
    was_leader = False
    leadership_lost = asyncio.Event()
    renewal_task: asyncio.Task | None = None

    logger.info("control_plane_starting", token=token, lock_ttl=ttl)
    while not stop.is_set():
        try:
            is_leader = await acquire_or_renew_leadership(
                redis_client, key=LEADER_LOCK_KEY, token=token, ttl=ttl
            )
        except Exception as exc:
            logger.warning("control_plane_leadership_check_failed", error=str(exc))
            is_leader = False

        # The independent renewal task (started below) may have already
        # discovered the lock is gone since the last tick; treat that as
        # authoritative even if the top-of-loop check above raced a fresh
        # acquisition (e.g. we won the lock back via SET NX right after
        # losing it) -- go through a clean demote/re-elect instead of
        # silently continuing on a stale task + a permanently-set event.
        if leadership_lost.is_set():
            is_leader = False

        if is_leader and not was_leader:
            logger.info("control_plane_became_leader", token=token)
            was_leader = True
            leadership_lost = asyncio.Event()
            renewal_task = asyncio.create_task(
                _leadership_renewal_loop(
                    redis_client,
                    key=LEADER_LOCK_KEY,
                    token=token,
                    ttl=ttl,
                    tick=tick,
                    leadership_lost=leadership_lost,
                )
            )
            await on_become_leader()
        elif not is_leader and was_leader:
            logger.info("control_plane_lost_leadership", token=token)
            was_leader = False
            await _cancel_renewal_task(renewal_task)
            renewal_task = None
            # Fresh event: a stale *already-set* leadership_lost would
            # otherwise permanently force is_leader False above on every
            # future iteration -- even after legitimately re-acquiring the
            # lock -- because the promotion branch (which mints a new event)
            # only runs when is_leader is True, which this same stale flag
            # would forever prevent. Reset here so a later re-acquisition can
            # promote normally.
            leadership_lost = asyncio.Event()

        if is_leader:
            try:
                await run_due_jobs(
                    redis_client, jobs, now=time.time(), leadership_lost=leadership_lost
                )
            except Exception as exc:
                logger.warning("control_plane_job_cycle_failed", error=str(exc))

        await _sleep_or_stop(stop, tick)

    await _cancel_renewal_task(renewal_task)
    if was_leader:
        await release_leadership(redis_client, key=LEADER_LOCK_KEY, token=token)
    logger.info("control_plane_stopped", token=token)


if __name__ == "__main__":
    asyncio.run(main())
