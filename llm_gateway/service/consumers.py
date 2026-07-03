"""Consumer registry: hashed bearer keys, per-consumer budgets & rate limits.

Tenancy policy
--------------
Every external caller of the gateway is a *consumer* row with its own bearer key
and its own ``rpm_limit`` / ``rpd_limit``. On each request the ``ConsumerAuth``
dependency spends one token from the consumer's admission lane
(``consumer:{id}``) via the shared :class:`RateBucket` — this check sits IN FRONT
of the global provider buckets. The provider buckets remain the hard floor: the
operator sizes each consumer's ``rpd_limit`` so the sum across consumers stays
below aggregate provider RPD headroom, so a hot consumer degrades to its own
consumer-bucket denials (a clean 429 with ``Retry-After``) rather than pushing
the shared provider lanes into upstream-provider 429s that would harm every
other consumer.

Key handling
------------
Keys are ``lgw_<32 hex>`` minted from :func:`secrets.token_hex`. Only the
SHA-256 hex digest is persisted (``key_hash``, unique); the plaintext is shown
exactly once at creation and is unrecoverable thereafter. Authentication hashes
the presented token and looks the digest up, with a 60s in-process positive
cache so a busy consumer does not add a DB round-trip per generation. That
positive cache is process-local: a disable (PATCH) takes effect immediately only
on the replica that served the PATCH — other replicas may keep admitting the
consumer for up to the 60s TTL until their own cached entry expires.
"""

from __future__ import annotations

import hashlib
import math
import secrets
import time
from dataclasses import dataclass

from fastapi import Header, HTTPException
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from llm_gateway import _host
from llm_gateway._host import LlmGatewayConsumer
from llm_gateway.admission.rate_bucket import RateBucket, RateDecision

KEY_PREFIX = "lgw_"
DEFAULT_RPM_LIMIT = 30
DEFAULT_RPD_LIMIT = 2000

# rpd denials surface retry_after_ms == -1 (blocked until the UTC day resets);
# RateBucket does not expose the seconds-until-reset, so emit a conservative
# fixed hint instead of a negative/zero Retry-After header.
_RPD_RETRY_FALLBACK_SECONDS = 3600

_CACHE_TTL_SECONDS = 60.0
# Positive cache only: token_hash -> (Consumer, monotonic expiry). Bounded by
# the (operator-managed, small) registry size since only resolved+enabled
# consumers are ever cached; a flood of invalid keys never populates it.
_CACHE: dict[str, tuple["Consumer", float]] = {}


@dataclass(frozen=True)
class Consumer:
    """Lightweight resolved consumer identity handed to request handlers."""

    id: str
    name: str
    rpm_limit: int
    rpd_limit: int
    enabled: bool


class ConsumerNameConflict(Exception):
    """Raised when a consumer name collides with an existing row."""

    def __init__(self, name: str):
        super().__init__(f"consumer name already exists: {name}")
        self.name = name


# ── Key helpers ────────────────────────────────────────────────────────────────


def mint_key() -> str:
    """Return a fresh plaintext bearer key: ``lgw_<32 hex>``."""
    return f"{KEY_PREFIX}{secrets.token_hex(16)}"


def hash_key(key: str) -> str:
    """Return the SHA-256 hex digest stored in ``key_hash``."""
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


# ── Session-factory seam (monkeypatched in tests) ──────────────────────────────


def _session_factory():
    """Return the async session factory. Indirected so tests can repoint it."""
    return _host.get_worker_session_factory()


# ── Positive cache ─────────────────────────────────────────────────────────────


def _cache_get(token_hash: str) -> Consumer | None:
    entry = _CACHE.get(token_hash)
    if entry is None:
        return None
    consumer, expiry = entry
    if expiry <= time.monotonic():
        _CACHE.pop(token_hash, None)
        return None
    return consumer


def _cache_put(token_hash: str, consumer: Consumer) -> None:
    _CACHE[token_hash] = (consumer, time.monotonic() + _CACHE_TTL_SECONDS)


def _cache_invalidate(token_hash: str) -> None:
    _CACHE.pop(token_hash, None)


def reset_cache() -> None:
    """Clear the positive cache (used by tests and after registry mutations)."""
    _CACHE.clear()


# ── Authentication ─────────────────────────────────────────────────────────────


async def authenticate_bearer(token: str) -> Consumer | None:
    """Resolve a plaintext bearer token to an enabled consumer, or ``None``.

    Hashes the token, serves a fresh positive-cache hit without a DB query, and
    otherwise loads the row by ``key_hash``. Disabled or unknown keys resolve to
    ``None`` (the caller maps that to 401) and are never cached.
    """
    if not token:
        return None
    token_hash = hash_key(token)
    cached = _cache_get(token_hash)
    if cached is not None:
        return cached

    factory = _session_factory()
    async with factory() as session:
        result = await session.execute(
            select(LlmGatewayConsumer).where(LlmGatewayConsumer.key_hash == token_hash)
        )
        row = result.scalar_one_or_none()

    if row is None or not row.enabled:
        return None
    consumer = Consumer(
        id=row.id,
        name=row.name,
        rpm_limit=row.rpm_limit,
        rpd_limit=row.rpd_limit,
        enabled=row.enabled,
    )
    _cache_put(token_hash, consumer)
    return consumer


def _parse_bearer(authorization: str | None) -> str | None:
    if not authorization:
        return None
    parts = authorization.split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    return parts[1].strip() or None


def _rate_bucket() -> RateBucket:
    """Build a RateBucket over the current host Redis (repointed in tests)."""
    return RateBucket(_host.redis_client)


def _retry_after_seconds(decision: RateDecision) -> int:
    if decision.retry_after_ms and decision.retry_after_ms > 0:
        return max(1, math.ceil(decision.retry_after_ms / 1000))
    return _RPD_RETRY_FALLBACK_SECONDS


class ConsumerAuth:
    """FastAPI dependency: authenticate the bearer key, then spend one token
    from the consumer's admission lane BEFORE any provider work runs.

    Raises 401 on a missing/malformed/unknown/disabled key and 429 (with a
    ``Retry-After`` header) when the consumer's own rpm/rpd budget is exhausted.
    """

    async def __call__(
        self,
        authorization: str | None = Header(default=None),
    ) -> Consumer:
        token = _parse_bearer(authorization)
        if token is None:
            raise HTTPException(status_code=401, detail="missing bearer token")
        consumer = await authenticate_bearer(token)
        if consumer is None:
            raise HTTPException(status_code=401, detail="invalid or disabled consumer key")
        decision = await _rate_bucket().check_and_consume(
            f"consumer:{consumer.id}", consumer.rpm_limit, consumer.rpd_limit
        )
        if not decision.allowed:
            raise HTTPException(
                status_code=429,
                detail="consumer rate limit exceeded",
                headers={"Retry-After": str(_retry_after_seconds(decision))},
            )
        return consumer


# ── Registry CRUD (used by the admin routes) ───────────────────────────────────


def _public_view(row: LlmGatewayConsumer) -> dict:
    """Admin-safe projection — never exposes ``key_hash``."""
    return {
        "id": row.id,
        "name": row.name,
        "rpm_limit": row.rpm_limit,
        "rpd_limit": row.rpd_limit,
        "enabled": row.enabled,
    }


async def create_consumer(
    name: str,
    rpm_limit: int = DEFAULT_RPM_LIMIT,
    rpd_limit: int = DEFAULT_RPD_LIMIT,
) -> tuple[dict, str]:
    """Create a consumer and return ``(public_view, plaintext_key)``.

    The plaintext key is returned to the caller exactly once; only its hash is
    stored.
    """
    key = mint_key()
    row = LlmGatewayConsumer(
        name=name,
        key_hash=hash_key(key),
        rpm_limit=rpm_limit,
        rpd_limit=rpd_limit,
    )
    factory = _session_factory()
    async with factory() as session:
        session.add(row)
        try:
            await session.commit()
        except IntegrityError:
            await session.rollback()
            raise ConsumerNameConflict(name) from None
        view = {
            "id": row.id,
            "name": row.name,
            "rpm_limit": row.rpm_limit,
            "rpd_limit": row.rpd_limit,
            "enabled": row.enabled,
        }
    return view, key


async def list_consumers() -> list[dict]:
    """Return every consumer as an admin-safe view (no hashes)."""
    factory = _session_factory()
    async with factory() as session:
        result = await session.execute(
            select(LlmGatewayConsumer).order_by(LlmGatewayConsumer.created_at)
        )
        rows = result.scalars().all()
        return [_public_view(row) for row in rows]


async def update_consumer(
    consumer_id: str,
    *,
    enabled: bool | None = None,
    rpm_limit: int | None = None,
    rpd_limit: int | None = None,
) -> dict | None:
    """Patch enable/disable and/or limits. Returns the updated view or ``None``.

    Invalidates the positive cache for the row so a disable takes effect
    immediately rather than after the 60s TTL.
    """
    factory = _session_factory()
    async with factory() as session:
        row = await session.get(LlmGatewayConsumer, consumer_id)
        if row is None:
            return None
        if enabled is not None:
            row.enabled = enabled
        if rpm_limit is not None:
            row.rpm_limit = rpm_limit
        if rpd_limit is not None:
            row.rpd_limit = rpd_limit
        await session.commit()
        _cache_invalidate(row.key_hash)
        return {
            "id": row.id,
            "name": row.name,
            "rpm_limit": row.rpm_limit,
            "rpd_limit": row.rpd_limit,
            "enabled": row.enabled,
        }
