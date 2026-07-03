"""Crash-safe concurrency permits. Never plain INCR/DECR: a counter has no
notion of *who* holds a slot, so a SIGKILLed holder leaks it forever. Model
each held permit as a ZSET member (score = absolute deadline_ms) instead --
every operation reaps expired members first (`ZREMRANGEBYSCORE -inf now`), so
a holder that dies without releasing frees its slot automatically once its
deadline passes, no watchdog process required.

Clock note: deadlines are wall-clock (`time.time()`), not monotonic -- this
is required because a deadline computed by one process/replica is compared
against `now_ms` read by a *different* process/replica via Redis, and
`time.monotonic()` has no meaning across processes. This assumes NTP-synced
clocks across replicas: the default `ttl_ms=30_000` gives roughly a 300x
margin over typical (<100ms) NTP skew, but do not run replicas with
unsynced clocks -- unbounded skew can make one replica reap a lease another
still considers live, or vice versa."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass

logger = logging.getLogger(__name__)

_ACQUIRE = """
redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', ARGV[1])
if redis.call('ZCARD', KEYS[1]) >= tonumber(ARGV[2]) then return 0 end
redis.call('ZADD', KEYS[1], tonumber(ARGV[1]) + tonumber(ARGV[3]), ARGV[4])
redis.call('PEXPIRE', KEYS[1], math.max(tonumber(ARGV[3]) * 4, 60000))
return 1
"""
_RENEW = """
if redis.call('ZSCORE', KEYS[1], ARGV[2]) == false then return 0 end
redis.call('ZADD', KEYS[1], 'XX', tonumber(ARGV[1]) + tonumber(ARGV[3]), ARGV[2])
redis.call('PEXPIRE', KEYS[1], math.max(tonumber(ARGV[3]) * 4, 60000))
return 1
"""
_RELEASE = "return redis.call('ZREM', KEYS[1], ARGV[1])"
_ACTIVE = """
redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', ARGV[1])
return redis.call('ZCARD', KEYS[1])
"""


@dataclass(frozen=True)
class Lease:
    lane: str
    token: str
    deadline_ms: int


class LeaseManager:
    def __init__(self, redis, key_prefix: str, ttl_ms: int = 30_000):
        self._prefix = key_prefix
        self._ttl_ms = ttl_ms
        self._acquire_script = redis.register_script(_ACQUIRE)
        self._renew_script = redis.register_script(_RENEW)
        self._release_script = redis.register_script(_RELEASE)
        self._active_script = redis.register_script(_ACTIVE)

    def _key(self, lane: str) -> str:
        return f"{self._prefix}:lease:{lane}"

    @staticmethod
    def _now(now_ms: int | None) -> int:
        return now_ms if now_ms is not None else int(time.time() * 1000)

    async def acquire(self, lane: str, limit: int, now_ms: int | None = None) -> Lease | None:
        now_ms = self._now(now_ms)
        token = uuid.uuid4().hex
        granted = await self._acquire_script(
            keys=[self._key(lane)], args=[now_ms, limit, self._ttl_ms, token],
        )
        if not int(granted):
            return None
        return Lease(lane=lane, token=token, deadline_ms=now_ms + self._ttl_ms)

    async def renew(self, lease: Lease, now_ms: int | None = None) -> bool:
        now_ms = self._now(now_ms)
        ok = await self._renew_script(
            keys=[self._key(lease.lane)], args=[now_ms, lease.token, self._ttl_ms],
        )
        return bool(int(ok))

    async def release(self, lease: Lease) -> None:
        await self._release_script(keys=[self._key(lease.lane)], args=[lease.token])

    async def active(self, lane: str, now_ms: int | None = None) -> int:
        now_ms = self._now(now_ms)
        return int(await self._active_script(keys=[self._key(lane)], args=[now_ms]))

    @asynccontextmanager
    async def holding(
        self,
        lane: str,
        limit: int,
        renew_every_ms: int = 10_000,
        on_lost: Callable[[], None] | None = None,
    ):
        """Acquire `lane` and yield the `Lease` (or `None` if the lane is
        currently full), keeping it alive with a background renewal task for
        the lifetime of the `async with` block.

        Background renewal loop resilience:
        - A transient exception from `renew()` (e.g. a momentary Redis
          error) is logged and the loop retries on the next tick -- one
          blip must not end protection for a still-live holder. The lease's
          own deadline is the fallback safety net if failures persist.
        - `renew()` returning `False` means the lease is confirmed lost
          (reaped, stolen, or otherwise gone) -- further renews are doomed
          by construction, so this logs a warning and stops the loop for
          good. `on_lost`, if given, is invoked exactly once (no arguments,
          not awaited) at that point so the caller can react (e.g. cancel
          in-flight work); the default (`None`) just logs.
        - On exit (normal or exceptional), the renewal task is always
          cancelled and awaited: both `CancelledError` (expected, from our
          own `cancel()`) and any other exception the task raised are
          swallowed so neither can mask the body's own exception, though
          non-cancellation exceptions are logged. `release()` then always
          runs, in its own try/except (a failure there is logged, not
          raised -- the lease's TTL is the backstop). Exceptions raised by
          the caller's code inside the `async with` block always propagate
          unmasked.
        """
        lease = await self.acquire(lane, limit)
        if lease is None:
            yield None
            return

        async def _renew_loop() -> None:
            while True:
                await asyncio.sleep(renew_every_ms / 1000)
                try:
                    renewed = await self.renew(lease)
                except Exception as exc:
                    # Broad on purpose: any transient renew() failure must not
                    # kill this loop. asyncio.CancelledError is a BaseException
                    # (not Exception) since Python 3.8, so our own
                    # task.cancel() still interrupts the loop correctly and is
                    # never caught here.
                    logger.warning(
                        "transient error renewing lease (lane=%r token=%r): %r; "
                        "retrying next tick",
                        lease.lane, lease.token, exc,
                    )
                    continue
                if not renewed:
                    logger.warning(
                        "lease lost (lane=%r token=%r): renew() returned False; "
                        "stopping background renewal",
                        lease.lane, lease.token,
                    )
                    if on_lost is not None:
                        on_lost()
                    return

        task = asyncio.create_task(_renew_loop())
        try:
            yield lease
        finally:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception as exc:
                logger.warning(
                    "renewal task for lease (lane=%r token=%r) ended with an "
                    "exception: %r",
                    lease.lane, lease.token, exc,
                )
            try:
                await self.release(lease)
            except Exception as exc:
                logger.warning(
                    "failed to release lease (lane=%r token=%r): %r; TTL "
                    "backstop will reap it",
                    lease.lane, lease.token, exc,
                )
