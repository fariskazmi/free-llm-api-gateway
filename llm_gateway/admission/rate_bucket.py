"""Proactive per-lane RPM+RPD limiter. Admission = consumption (no refunds:
a crashed request still spent provider quota in the worst case, so we count
it — conservative by design). RPM is a sliding 60s log (no fixed-window
boundary bursts); RPD is a UTC-day counter (matches most free tiers' reset;
providers with other anchors get headroom via the safety margin in Task 5)."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass

_SCRIPT = """
local zkey = KEYS[1]
local dkey = KEYS[2]
local now = tonumber(ARGV[1])
local rpm = tonumber(ARGV[2])
local rpd = tonumber(ARGV[3])
local day_ttl = tonumber(ARGV[4])
local member = ARGV[5]

redis.call('ZREMRANGEBYSCORE', zkey, '-inf', now - 60000)
local rpm_used = redis.call('ZCARD', zkey)
if rpm_used >= rpm then
  local oldest = redis.call('ZRANGE', zkey, 0, 0, 'WITHSCORES')
  local retry
  if #oldest == 0 then
    -- Empty ZSET only happens when rpm_limit <= 0 (lane disabled): no
    -- oldest entry to measure against, so deny for a full window. A
    -- too-long retry is ban-safe; a crash on nil arithmetic is not.
    retry = 60000
  else
    retry = 60000 - (now - tonumber(oldest[2]))
    if retry < 1 then retry = 1 end
  end
  return {0, 'rpm', retry, rpm_used, tonumber(redis.call('GET', dkey) or '0')}
end
local rpd_used = tonumber(redis.call('GET', dkey) or '0')
if rpd_used >= rpd then
  return {0, 'rpd', -1, rpm_used, rpd_used}
end
redis.call('ZADD', zkey, now, member)
redis.call('EXPIRE', zkey, 120)
local new_rpd = redis.call('INCR', dkey)
if new_rpd == 1 then redis.call('EXPIRE', dkey, day_ttl) end
return {1, '', 0, rpm_used + 1, new_rpd}
"""


@dataclass(frozen=True)
class RateDecision:
    allowed: bool
    reason: str          # '' | 'rpm' | 'rpd'
    retry_after_ms: int  # -1 = blocked until day reset
    rpm_used: int
    rpd_used: int


class RateBucket:
    def __init__(self, redis, key_prefix: str = "ai:adm"):
        self._redis = redis
        self._prefix = key_prefix
        self._script = redis.register_script(_SCRIPT)

    def _keys(self, lane: str, now_ms: int) -> tuple[str, str, int]:
        day_seconds = 86_400
        day = now_ms // 1000 // day_seconds
        day_ttl = day_seconds - (now_ms // 1000 % day_seconds) + 60
        return (
            f"{self._prefix}:rpm:{lane}",
            f"{self._prefix}:rpd:{lane}:{day}",
            day_ttl,
        )

    async def check_and_consume(
        self, lane: str, rpm_limit: int, rpd_limit: int, now_ms: int | None = None
    ) -> RateDecision:
        now_ms = now_ms if now_ms is not None else int(time.time() * 1000)
        zkey, dkey, day_ttl = self._keys(lane, now_ms)
        member = f"{now_ms}:{uuid.uuid4().hex[:8]}"
        raw = await self._script(
            keys=[zkey, dkey],
            args=[now_ms, rpm_limit, rpd_limit, day_ttl, member],
        )
        return RateDecision(
            allowed=bool(int(raw[0])), reason=raw[1] or "",
            retry_after_ms=int(raw[2]), rpm_used=int(raw[3]), rpd_used=int(raw[4]),
        )
