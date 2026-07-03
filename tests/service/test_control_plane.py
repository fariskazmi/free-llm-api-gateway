"""Control-plane leader election and job gating.

These exercise real Lua CAS semantics, so they need a live Redis (REDIS_TEST_URL)
— skipped otherwise via the ``control_redis`` fixture.
"""

import asyncio
import contextlib
import time

import pytest

from llm_gateway import control_plane
from llm_gateway.control_plane import (
    Job,
    acquire_or_renew_leadership,
    release_leadership,
    run_due_jobs,
    run_leader_iteration,
)

pytestmark = pytest.mark.redis


async def test_leader_lock_excludes_second_instance(control_redis):
    client, prefix = control_redis
    key = f"{prefix}:leader"

    # First instance wins; a second instance with a different token cannot.
    assert await acquire_or_renew_leadership(client, key=key, token="A", ttl=300) is True
    assert await acquire_or_renew_leadership(client, key=key, token="B", ttl=300) is False

    # The incumbent renews (CAS expire on its own token) and stays leader.
    assert await acquire_or_renew_leadership(client, key=key, token="A", ttl=300) is True
    assert await acquire_or_renew_leadership(client, key=key, token="B", ttl=300) is False

    # After the incumbent releases, another instance can take over.
    await release_leadership(client, key=key, token="A")
    assert await acquire_or_renew_leadership(client, key=key, token="B", ttl=300) is True


async def test_release_only_affects_own_token(control_redis):
    client, prefix = control_redis
    key = f"{prefix}:leader"
    assert await acquire_or_renew_leadership(client, key=key, token="A", ttl=300) is True
    # A stale releaser must not evict the current leader.
    await release_leadership(client, key=key, token="stale")
    assert await acquire_or_renew_leadership(client, key=key, token="B", ttl=300) is False


async def test_non_leader_does_not_run_jobs(control_redis):
    client, prefix = control_redis
    key = f"{prefix}:leader"
    # Someone else already holds leadership.
    await client.set(key, "incumbent", nx=True, ex=300)

    ran: list[str] = []

    async def _job():
        ran.append("ran")

    jobs = [Job(name=f"{prefix}:job", interval_seconds=1.0, run=_job)]
    is_leader = await run_leader_iteration(
        client, key=key, token="me", ttl=300, jobs=jobs
    )

    assert is_leader is False
    assert ran == []


async def test_leader_defers_first_run_then_runs_when_due(control_redis):
    client, prefix = control_redis
    key = f"{prefix}:leader"
    job_name = f"{prefix}:job"
    next_run_key = control_plane.NEXT_RUN_KEY_TEMPLATE.format(job=job_name)

    ran: list[str] = []

    async def _job():
        ran.append("ran")

    jobs = [Job(name=job_name, interval_seconds=100.0, run=_job)]
    now = time.time()
    try:
        # First leader iteration: job is deferred one interval (startup already
        # primes the pool), so it does NOT run immediately.
        assert (
            await run_leader_iteration(
                client, key=key, token="me", ttl=300, jobs=jobs, now=now
            )
            is True
        )
        assert ran == []

        # Still within the interval -> still not due.
        await run_due_jobs(client, jobs, now=now + 1)
        assert ran == []

        # Past the interval -> runs exactly once and re-arms.
        await run_due_jobs(client, jobs, now=now + 101)
        assert ran == ["ran"]
    finally:
        await client.delete(next_run_key)


async def _cancel(task: "asyncio.Task | None") -> None:
    if task is None:
        return
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task


async def test_renewal_task_keeps_lock_alive_across_job_longer_than_ttl(control_redis):
    # The independent renewal task must renew on its OWN tick, not gated on
    # the job loop -- else a job slower than the lock's TTL lets the lock
    # expire mid-job and a second instance can steal leadership (double-run
    # hazard). ttl=3s, tick=ttl/3=1s (matches main()'s formula), job sleeps 5s.
    client, prefix = control_redis
    key = f"{prefix}:leader"
    token = "leader-token"
    ttl = 3
    tick = 1.0
    job_name = f"{prefix}:slow-job"

    assert await acquire_or_renew_leadership(client, key=key, token=token, ttl=ttl) is True

    leadership_lost = asyncio.Event()
    renewal_task = asyncio.create_task(
        control_plane._leadership_renewal_loop(
            client, key=key, token=token, ttl=ttl, tick=tick, leadership_lost=leadership_lost
        )
    )

    async def _slow_job():
        await asyncio.sleep(5)  # longer than ttl=3s

    jobs = [Job(name=job_name, interval_seconds=0.01, run=_slow_job)]
    now = time.time()
    try:
        await run_due_jobs(client, jobs, now=now)  # primes: defers first run
        await run_due_jobs(
            client, jobs, now=now + 1, leadership_lost=leadership_lost
        )  # due now; runs the 5s job

        # The lock must have survived the whole 5s job despite ttl=3s,
        # because the independent task renewed it every ~1s throughout.
        assert await client.get(key) == token
        assert not leadership_lost.is_set()
    finally:
        await _cancel(renewal_task)
        await client.delete(key)
        await client.delete(control_plane.NEXT_RUN_KEY_TEMPLATE.format(job=job_name))


async def test_leadership_lost_mid_job_stops_further_jobs_this_cycle(control_redis):
    # If the lock is stolen/expired/deleted out from under us mid-job, the
    # independent renewal task must notice on its next tick, set
    # `leadership_lost`, and the job loop must stop BEFORE starting the next
    # due job in this cycle (it must not run and must not reschedule it --
    # a possibly-new leader owns that now).
    client, prefix = control_redis
    key = f"{prefix}:leader"
    token = "leader-token"
    ttl = 3
    tick = 1.0
    job_a_name = f"{prefix}:job-a"
    job_b_name = f"{prefix}:job-b"

    assert await acquire_or_renew_leadership(client, key=key, token=token, ttl=ttl) is True

    leadership_lost = asyncio.Event()
    renewal_task = asyncio.create_task(
        control_plane._leadership_renewal_loop(
            client, key=key, token=token, ttl=ttl, tick=tick, leadership_lost=leadership_lost
        )
    )

    ran: list[str] = []

    async def _job_a():
        # Simulate the lock being externally deleted (reaped/stolen) while
        # job_a is in flight, then give the renewal task's ~1s tick time to
        # notice before job_a itself finishes.
        await client.delete(key)
        await asyncio.sleep(2.0)
        ran.append("a")

    async def _job_b():
        ran.append("b")

    jobs = [
        Job(name=job_a_name, interval_seconds=0.01, run=_job_a),
        Job(name=job_b_name, interval_seconds=0.01, run=_job_b),
    ]
    now = time.time()
    try:
        await run_due_jobs(client, jobs, now=now)  # primes both: defers first run
        await run_due_jobs(
            client, jobs, now=now + 1, leadership_lost=leadership_lost
        )  # both due now

        assert ran == ["a"]  # job_b must NOT run: leadership was lost between jobs
        assert leadership_lost.is_set()
    finally:
        await _cancel(renewal_task)
        await client.delete(key)
        await client.delete(control_plane.NEXT_RUN_KEY_TEMPLATE.format(job=job_a_name))
        await client.delete(control_plane.NEXT_RUN_KEY_TEMPLATE.format(job=job_b_name))
