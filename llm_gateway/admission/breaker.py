"""Distributed circuit breaker + write-through cooldown store. Replaces the
old per-process "N consecutive failures" trip predicate -- "consecutive" is
incoherent once failure history is spread across replicas, since each
replica only ever sees its own slice of the traffic (LLM_ROUTER_EXTRACTION_
PLAN.md §5.3/§6) -- with "N non-rate-limit failures within a rolling
window," counted in one shared Redis ZSET so every replica agrees on trip
state.

Rate-limit kinds (429s, quota-exhaustion) never count toward the trip: the
provider already told us exactly when it will be available again, so they
only set a cooldown key and bypass the failure log entirely -- a busy-but-
healthy lane must not get circuit-broken alongside a genuinely failing one.
Cooldown writes are write-through: callers MUST `await record_failure(...)`
before routing around the failure -- a dropped/fire-and-forgotten cooldown
write means another replica immediately re-hammers a provider that just told
us to back off."""

from __future__ import annotations

import logging
import math
import time
import uuid

logger = logging.getLogger(__name__)

# KEYS[1]=flog (ZSET), KEYS[2]=trip. Trim-to-window, append, then count and
# maybe trip -- all in one script so the trip decision and the SET that
# enacts it can never race a concurrent observer's read (no read-then-set
# gap between "count >= threshold" and the trip key actually existing).
_RECORD_FAILURE = """
local flog = KEYS[1]
local trip = KEYS[2]
local now = tonumber(ARGV[1])
local window_ms = tonumber(ARGV[2])
local threshold = tonumber(ARGV[3])
local trip_seconds = tonumber(ARGV[4])
local flog_ttl = tonumber(ARGV[5])
local member = ARGV[6]

redis.call('ZREMRANGEBYSCORE', flog, '-inf', now - window_ms)
redis.call('ZADD', flog, now, member)
redis.call('EXPIRE', flog, flog_ttl)
local count = redis.call('ZCARD', flog)
local tripped = 0
if count >= threshold then
  redis.call('SET', trip, 1, 'EX', trip_seconds)
  tripped = 1
end
return {count, tripped}
"""

# KEYS[1]=cool. Keep-max PTTL semantics: a shorter cooldown must never
# shrink a longer one already in flight. Ban vector this closes: a
# `quota_exhausted` write sets 86400s, then a racing `rate_limited` write
# (e.g. from another replica, or a retried request) sets 75s -- a plain
# `SET ... EX` is last-write-wins and would free the lane back into
# rotation ~86325s before the provider's real quota reset. PTTL: -2 means
# the key is absent (always write), -1 means no expiry (never shrink --
# treat as already-max), otherwise compare remaining ms directly.
_COOLDOWN_KEEP_MAX = """
local cur = redis.call('PTTL', KEYS[1])
local new = tonumber(ARGV[1])
if cur == -2 or (cur ~= -1 and new > cur) then
  redis.call('SET', KEYS[1], 1, 'PX', new)
end
return 1
"""


class DistributedBreaker:
    def __init__(
        self,
        redis,
        key_prefix: str,
        failure_threshold: int,
        *,
        window_seconds: int = 600,
        trip_seconds: int,
        rate_limit_kinds: frozenset[str] = frozenset({"rate_limited", "quota_exhausted"}),
    ):
        self._redis = redis
        self._prefix = key_prefix
        self._failure_threshold = failure_threshold
        self._window_seconds = window_seconds
        self._trip_seconds = trip_seconds
        self._rate_limit_kinds = rate_limit_kinds
        self._record_failure_script = redis.register_script(_RECORD_FAILURE)
        self._cooldown_script = redis.register_script(_COOLDOWN_KEEP_MAX)

    def _flog_key(self, lane: str) -> str:
        return f"{self._prefix}:flog:{lane}"

    def _trip_key(self, lane: str) -> str:
        return f"{self._prefix}:trip:{lane}"

    def _cool_key(self, lane: str) -> str:
        return f"{self._prefix}:cool:{lane}"

    @staticmethod
    def _now(now_ms: int | None) -> int:
        return now_ms if now_ms is not None else int(time.time() * 1000)

    async def record_failure(
        self,
        lane: str,
        kind: str,
        cooldown_seconds: float | None,
        now_ms: int | None = None,
    ) -> None:
        now_ms = self._now(now_ms)
        if cooldown_seconds is not None:
            # Keep-max via Lua (see _COOLDOWN_KEEP_MAX): a plain SET EX is
            # last-write-wins and a shorter cooldown racing in after a
            # longer one must never shrink it -- see the ban vector in the
            # script's comment. Round UP (never down) into milliseconds: a
            # truncated-down cooldown could let a caller through before the
            # provider-supplied backoff has really elapsed. Write-through:
            # callers await this before routing around the failure.
            cooldown_ms = max(1, math.ceil(cooldown_seconds * 1000))
            await self._cooldown_script(keys=[self._cool_key(lane)], args=[cooldown_ms])
        if kind in self._rate_limit_kinds:
            return  # rate-limit kinds bypass the failure log entirely
        member = f"{now_ms}:{uuid.uuid4().hex[:8]}"
        raw = await self._record_failure_script(
            keys=[self._flog_key(lane), self._trip_key(lane)],
            args=[
                now_ms,
                self._window_seconds * 1000,
                self._failure_threshold,
                self._trip_seconds,
                self._window_seconds * 2,  # flog TTL: no immortal keys
                member,
            ],
        )
        count, tripped = int(raw[0]), bool(int(raw[1]))
        if tripped:
            logger.warning(
                "breaker tripped (lane=%r): %d non-rate-limit failure(s) in "
                "the last %ds window (threshold=%d)",
                lane, count, self._window_seconds, self._failure_threshold,
            )

    async def record_success(self, lane: str) -> None:
        # Clears the rolling failure log only. An active trip or cooldown is
        # left alone and expires on its own EX -- one success mid-outage
        # should not silently un-trip a lane every other replica still
        # (correctly) sees as broken.
        #
        # DEL-on-success intentionally mirrors the legacy per-process
        # breaker's consecutive-failure reset -- an interspersed success
        # re-arms the full threshold. A failure-RATIO breaker is a
        # deliberate non-goal for P1 (behavior parity); see roadmap backlog.
        await self._redis.delete(self._flog_key(lane))

    async def blocked_lanes(self, lanes: list[str]) -> set[str]:
        """One pipelined round-trip: EXISTS trip+cool for every lane in the
        candidate walk. Read-only -- never creates or touches a key."""
        if not lanes:
            return set()
        pipe = self._redis.pipeline(transaction=False)
        for lane in lanes:
            pipe.exists(self._trip_key(lane))
            pipe.exists(self._cool_key(lane))
        results = await pipe.execute()
        return {
            lane
            for lane, tripped, cooled in zip(lanes, results[0::2], results[1::2])
            if tripped or cooled
        }
