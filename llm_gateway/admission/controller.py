"""The router facade's single admission choke point (P1 Task 6).

`AdmissionController` composes the three finished primitives — the RPM+RPD
`RateBucket` (rate_bucket.py), the crash-safe concurrency `LeaseManager`
(leases.py), and the `DistributedBreaker` + write-through cooldown store
(breaker.py) — into the four calls the facade makes per generation:

  * ``admit(provider, credential_id)`` before a dispatch,
  * ``release(admission)`` after it,
  * ``report_failure(...)`` / ``report_success(...)`` write-through on the
    outcome, and
  * ``blocked(lanes)`` once per walk to pre-filter cooldown/tripped lanes.

**Admit order (binding): rate bucket first, then lease.** The bucket check IS
consumption (see rate_bucket.py) — so if the bucket allows but the lease is
then unavailable, we have already burned one rate token. That is accepted and
documented: over-counting rate is the conservative (ban-safe) direction, and
concurrency contention is transient, so the next attempt reuses freed slots.

**Fail CLOSED, never open.** Every method wraps the redis fault set
(`redis.exceptions.RedisError`, builtin `ConnectionError`,
`asyncio.TimeoutError`) and, on the first fault, flips the whole controller to
`LocalFallbackController` — a *conservative* process-local clamp
(concurrency-1 per provider lane + a 6/min sliding window per lane) that keeps
a single replica from stampeding a free tier into a ban while Redis is gone.
The flip is logged exactly once (``admission_redis_down_fail_closed``); a
throttled 60s PING probe flips back automatically when Redis returns. Fallback
state is per-process by design — we cannot coordinate replicas without Redis.

Lane naming (binding, mirrored at every call site and in the facade):
``provider`` when ``credential_id`` is None, else ``f"{provider}:{credential_id}"``.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import redis.exceptions

from llm_gateway.admission.breaker import DistributedBreaker
from llm_gateway.admission.leases import Lease, LeaseManager
from llm_gateway.admission.limits import effective_limits
from llm_gateway.admission.rate_bucket import RateBucket
from llm_gateway.service import metrics

if TYPE_CHECKING:
    from llm_gateway.settings import GatewaySettings

logger = logging.getLogger(__name__)

# Redis faults that must flip us to the local fail-CLOSED fallback.
# redis-py's own ConnectionError/TimeoutError are RedisError subclasses (so
# covered by the base); builtin ConnectionError and asyncio.TimeoutError (a hung
# socket surfacing through asyncio.wait_for) are NOT, so both are listed too.
_REDIS_FAULTS: tuple[type[BaseException], ...] = (
    redis.exceptions.RedisError,
    ConnectionError,
    asyncio.TimeoutError,
)

# Rolling failure-window for the distributed breaker (seconds). Matches the
# primitive's own default and the roadmap §5.3 spec; the legacy per-process
# breaker had no window (it counted "consecutive" failures).
_BREAKER_WINDOW_SECONDS = 600

# Local fail-CLOSED clamp constants. Deliberately tight — the fallback exists
# to protect keys from bans, not to sustain throughput, while Redis is down.
_FALLBACK_CONCURRENCY = 1
_FALLBACK_WINDOW_LIMIT = 6
_FALLBACK_WINDOW_SECONDS = 60.0
_FALLBACK_REPROBE_SECONDS = 60.0

# Advisory retry hint (ms) when a lease is contended rather than rate-capped.
# The serial candidate walk just moves to the next candidate, so this is only
# surfaced for logging/observability, never slept on.
_LEASE_BUSY_RETRY_MS = 1000


@dataclass(frozen=True)
class Admission:
    """Outcome of an ``admit`` call. ``lease`` is the concurrency permit to hand
    to ``release``; it is None whenever ``allowed`` is False."""

    allowed: bool
    lease: Lease | None
    reason: str
    retry_after_ms: int


def _lane(provider: str, credential_id: str | None) -> str:
    return provider if credential_id is None else f"{provider}:{credential_id}"


# P2.4: maps an Admission.reason to the binding rpm/rpd/lease/breaker/cooldown
# metric label set. LocalFallbackController's "local_rate"/"local_concurrency"
# (used both by the Redis-down fail-closed clamp and by local admission mode)
# have no rpm/rpd/lease distinction of their own; folded into the closest
# bucket -- they express the same operator-facing concept (a rate cap or a
# concurrency cap) via a different code path.
_DENIAL_REASON_MAP: dict[str, str] = {
    "rate_rpm": "rpm",
    "rate_rpd": "rpd",
    "lease_unavailable": "lease",
    "local_rate": "rpm",
    "local_concurrency": "lease",
}


def _base_provider(lane: str) -> str:
    """Strip an optional ``:credential_id`` suffix for the Prometheus
    ``provider`` label -- metrics are scoped per provider, not per
    credential, so cardinality stays bounded regardless of how many
    credentials a deploy configures per provider."""
    return lane.split(":", 1)[0]


def _parse_provider_concurrency_limits(raw: str, *, default_limit: int) -> dict[str, int]:
    """Mirror of ``ModelPool._parse_provider_concurrency_limits`` (the facade),
    kept local so the admission package stays decoupled from the ~5.6k-line
    facade when it is extracted into the standalone service. Both read the same
    ``AI_PROVIDER_CONCURRENCY_LIMITS`` ``name=int,...`` env format."""
    limits: dict[str, int] = {}
    for chunk in raw.split(","):
        if "=" not in chunk:
            continue
        provider, value = (part.strip() for part in chunk.split("=", 1))
        if not provider:
            continue
        try:
            limit = int(value)
        except ValueError:
            continue
        if limit <= 0:
            continue
        limits[provider] = max(1, limit)
    return limits


class LocalFallbackController:
    """Process-local concurrency clamp. Two callers, one implementation:

    1. **Shared mode, Redis-down (fail-CLOSED).** ``AdmissionController`` builds
       one with the defaults below — hard ``asyncio.Semaphore(1)`` per lane plus a
       6-requests / 60s sliding window — a deliberately tight clamp that keeps a
       single replica from stampeding a free tier into a ban while Redis is gone.
    2. **Local mode (P1.12).** The facade builds one parameterized with the real
       per-provider concurrency caps (``AI_PROVIDER_CONCURRENCY_LIMITS``) and the
       rate window disabled (``window_limit=None``), so it replaces the retired
       per-process ``asyncio.Semaphore`` path with identical per-provider caps and
       no rate limiting — the rollback / single-node dispatch guard.

    Both check non-blockingly — a denial simply skips the candidate, exactly as a
    Redis-backed denial would. Held permits are tracked by token so ``release``
    frees the right semaphore regardless of which mode issued the admission.
    """

    def __init__(
        self,
        *,
        concurrency_limits: dict[str, int] | None = None,
        concurrency_default: int = _FALLBACK_CONCURRENCY,
        window_limit: int | None = _FALLBACK_WINDOW_LIMIT,
        window_seconds: float = _FALLBACK_WINDOW_SECONDS,
    ) -> None:
        # Concurrency caps are resolved per PROVIDER (matching the retired
        # facade semaphore, which keyed limits on provider); the semaphore
        # instances are keyed per LANE so distinct credentials do not share one.
        self._concurrency_limits = dict(concurrency_limits or {})
        self._concurrency_default = max(1, int(concurrency_default))
        # None disables the sliding rate window entirely (local mode never rate
        # limited — only shared-mode fail-closed uses the conservative clamp).
        self._window_limit = None if window_limit is None else max(1, int(window_limit))
        self._window_seconds = float(window_seconds)
        self._semaphores: dict[str, asyncio.Semaphore] = {}
        self._windows: dict[str, deque[float]] = {}
        self._held: dict[str, tuple[str, asyncio.Semaphore]] = {}

    async def admit(self, provider: str, credential_id: str | None) -> Admission:
        lane = _lane(provider, credential_id)
        now = time.monotonic()
        window: deque[float] | None = None
        if self._window_limit is not None:
            window = self._windows.setdefault(lane, deque())
            while window and window[0] <= now - self._window_seconds:
                window.popleft()
            if len(window) >= self._window_limit:
                return Admission(False, None, "local_rate", int(self._window_seconds * 1000))
        limit = self._concurrency_limits.get(provider, self._concurrency_default)
        sem = self._semaphores.setdefault(lane, asyncio.Semaphore(limit))
        if sem.locked():
            return Admission(False, None, "local_concurrency", _LEASE_BUSY_RETRY_MS)
        # Safe: a Semaphore with a free permit acquires without suspending, so no
        # other coroutine can interleave between the locked() check and acquire()
        # under a single event loop.
        await sem.acquire()
        if window is not None:
            window.append(now)
        token = uuid.uuid4().hex
        self._held[token] = (lane, sem)
        # Synthetic Lease so Admission.lease typing holds end-to-end; deadline_ms
        # is advisory (the local clamp has no distributed reaper).
        lease = Lease(lane=lane, token=token, deadline_ms=int(time.time() * 1000))
        return Admission(True, lease, "local_fallback", 0)

    def owns(self, token: str) -> bool:
        return token in self._held

    def release(self, lease: Lease) -> None:
        entry = self._held.pop(lease.token, None)
        if entry is not None:
            _lane_name, sem = entry
            sem.release()


class AdmissionController:
    def __init__(
        self,
        settings: "GatewaySettings",
        redis: Any,
        *,
        key_prefix: str = "ai:adm",
    ) -> None:
        self._settings = settings
        self._redis = redis
        self._rate = RateBucket(redis, key_prefix=key_prefix)
        self._leases = LeaseManager(redis, key_prefix)
        self._breaker = DistributedBreaker(
            redis,
            key_prefix,
            failure_threshold=max(1, int(settings.AI_PROVIDER_FAILURE_THRESHOLD)),
            window_seconds=_BREAKER_WINDOW_SECONDS,
            trip_seconds=max(1, int(settings.AI_PROVIDER_CIRCUIT_BREAKER_MINUTES)) * 60,
        )
        self._concurrency_default = max(1, int(settings.AI_PROVIDER_CONCURRENCY_DEFAULT))
        self._concurrency_limits = _parse_provider_concurrency_limits(
            settings.AI_PROVIDER_CONCURRENCY_LIMITS,
            default_limit=self._concurrency_default,
        )
        self._fallback = LocalFallbackController()
        self._fallback_active = False
        self._last_probe = 0.0

    def _concurrency_limit(self, provider: str) -> int:
        return self._concurrency_limits.get(provider, self._concurrency_default)

    # ------------------------------------------------------------------ #
    # Fail-closed plumbing
    # ------------------------------------------------------------------ #
    def _enter_fallback(self, exc: BaseException) -> None:
        """Flip to the local clamp. Logs the transition ONCE per flip (not per
        call) so a Redis outage does not flood the log."""
        if not self._fallback_active:
            self._fallback_active = True
            self._last_probe = time.monotonic()
            logger.warning(
                "admission_redis_down_fail_closed: %r; using local concurrency-1 "
                "+ %d/min per-lane clamp until Redis returns",
                exc,
                _FALLBACK_WINDOW_LIMIT,
            )

    async def _redis_recovered(self) -> bool:
        """Throttled to one PING / 60s while in fallback. Flips back on success."""
        now = time.monotonic()
        if now - self._last_probe < _FALLBACK_REPROBE_SECONDS:
            return False
        self._last_probe = now
        try:
            await self._redis.ping()
        except _REDIS_FAULTS:
            return False
        self._fallback_active = False
        logger.info("admission_redis_recovered: resuming distributed admission control")
        return True

    async def _use_redis(self) -> bool:
        """True → attempt the Redis path; False → stay on the local fallback."""
        if not self._fallback_active:
            return True
        return await self._redis_recovered()

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    async def admit(self, provider: str, credential_id: str | None) -> Admission:
        if not await self._use_redis():
            return self._observe_admission(
                provider, await self._fallback.admit(provider, credential_id)
            )
        lane = _lane(provider, credential_id)
        try:
            rpm, rpd = effective_limits(provider, self._settings)
            decision = await self._rate.check_and_consume(lane, rpm, rpd)
            if not decision.allowed:
                # A denied bucket check does NOT consume (see rate_bucket.py).
                return self._observe_admission(
                    provider,
                    Admission(False, None, f"rate_{decision.reason}", decision.retry_after_ms),
                )
            lease = await self._leases.acquire(lane, self._concurrency_limit(provider))
            if lease is None:
                # One rate token already burned (documented, conservative): the
                # bucket passed but no concurrency slot was free.
                return self._observe_admission(
                    provider, Admission(False, None, "lease_unavailable", _LEASE_BUSY_RETRY_MS)
                )
            return Admission(True, lease, "admitted", 0)
        except _REDIS_FAULTS as exc:
            self._enter_fallback(exc)
            return self._observe_admission(
                provider, await self._fallback.admit(provider, credential_id)
            )

    @staticmethod
    def _observe_admission(provider: str, admission: Admission) -> Admission:
        """P2.4: llm_gateway_admission_denials_total on every denial. Pure
        pass-through on an allowed Admission (including the local-fallback's
        own "admitted"-equivalent "local_fallback").

        Fail-open (fix round 1): a metrics-layer exception here must never
        escape -- admit()'s own try/except only catches _REDIS_FAULTS, so an
        unguarded raise would 500 a generation over a Prometheus bug."""
        try:
            if not admission.allowed:
                reason = _DENIAL_REASON_MAP.get(admission.reason, admission.reason)
                metrics.admission_denials_total.labels(provider=provider, reason=reason).inc()
        except Exception:
            logger.warning("metrics_recording_failed", exc_info=True)
        return admission

    async def release(self, admission: Admission) -> None:
        lease = admission.lease
        if lease is None:
            return
        if self._fallback.owns(lease.token):
            self._fallback.release(lease)
            return
        try:
            await self._leases.release(lease)
        except _REDIS_FAULTS as exc:
            # Can't DEL the lease member; its TTL reaper (leases.py) frees the
            # slot. Flip so subsequent admits use the local clamp.
            self._enter_fallback(exc)

    async def report_failure(
        self,
        provider: str,
        credential_id: str | None,
        model: str,
        kind: str,
        cooldown_seconds: float | None,
    ) -> None:
        """Write-through the failure so a 429/quota/outage is visible to every
        replica BEFORE any redispatch. ``kind`` is the engine's
        ``AvailabilityStatus.value`` (lowercase) — ``rate_limited`` /
        ``quota_exhausted`` set a cooldown only (never trip); everything else
        also counts toward the rolling trip. ``model`` is accepted for interface
        completeness but unused: the breaker keys on the (provider[:credential])
        lane, not the model, in P1.
        """
        if not await self._use_redis():
            return  # local fallback has no shared breaker; the admit clamp guards
        lane = _lane(provider, credential_id)
        try:
            await self._breaker.record_failure(lane, kind, cooldown_seconds)
        except _REDIS_FAULTS as exc:
            self._enter_fallback(exc)

    async def report_success(self, provider: str, credential_id: str | None) -> None:
        if not await self._use_redis():
            return
        lane = _lane(provider, credential_id)
        try:
            await self._breaker.record_success(lane)
        except _REDIS_FAULTS as exc:
            self._enter_fallback(exc)

    async def blocked(self, lanes: list[str] | set[str]) -> set[str]:
        lanes = list(lanes)
        if not lanes:
            return set()
        if not await self._use_redis():
            return set()  # no shared breaker view; the admit clamp is the guard
        try:
            blocked_lanes = await self._breaker.blocked_lanes(lanes)
        except _REDIS_FAULTS as exc:
            self._enter_fallback(exc)
            return set()
        self._observe_breaker_gauge(lanes, blocked_lanes)
        return blocked_lanes

    @staticmethod
    def _observe_breaker_gauge(lanes: list[str], blocked_lanes: set[str]) -> None:
        """P2.4 llm_gateway_breaker_open + admission_denials_total(reason=
        "breaker") from the pre-dispatch blocked() pre-filter.

        APPROXIMATION (documented in metrics.py): breaker.py's
        blocked_lanes() does one pipelined EXISTS across both the
        circuit-trip key and the write-through cooldown key and returns
        their union, so this call site cannot cheaply tell a genuine trip
        from a rate-limit cooldown -- both fold into reason="breaker" here.
        "cooldown" stays reserved in the metric's label set for if/when
        breaker.py exposes a per-lane cause split; distinguishing it today
        would need either a second Redis round-trip or duplicating
        breaker.py's private key-naming scheme, neither of which is worth it
        for a coarse health signal.

        The gauge is per-provider, not per-lane: when multiple credentials
        share a provider, group first so it reads 1 whenever ANY checked
        lane for that provider is blocked, independent of iteration order.

        Fail-open (fix round 1): wrapped so a metrics-layer exception can't
        escape into blocked()'s caller -- same rationale as
        _observe_admission above.
        """
        try:
            per_provider: dict[str, bool] = {}
            for lane in lanes:
                provider = _base_provider(lane)
                is_blocked = lane in blocked_lanes
                per_provider[provider] = per_provider.get(provider, False) or is_blocked
                if is_blocked:
                    metrics.admission_denials_total.labels(provider=provider, reason="breaker").inc()
            for provider, is_blocked in per_provider.items():
                metrics.breaker_open.labels(provider=provider).set(1 if is_blocked else 0)
        except Exception:
            logger.warning("metrics_recording_failed", exc_info=True)
