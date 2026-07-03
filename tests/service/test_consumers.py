"""Consumer registry (P2.1): hashed keys, budgets, per-consumer rate limits.

Hermetic seams:
* DB — a fresh in-memory SQLite (StaticPool) with just the
  ``llm_gateway_consumers`` table; ``consumers._session_factory`` is monkeypatched
  to it so nothing touches the dev Postgres.
* Rate bucket — ``consumers._rate_bucket`` is monkeypatched (a deny-stub for the
  fast unit paths; a real ``RateBucket`` over ``admission_redis`` for the one
  redis-marked full-path test).
"""

import httpx
import pytest
import pytest_asyncio
from fastapi import Depends, FastAPI, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from llm_gateway._host import LlmGatewayConsumer
from llm_gateway.admission.rate_bucket import RateBucket, RateDecision
from llm_gateway.service import app as app_module
from llm_gateway.service import consumers
from llm_gateway.settings import gateway_settings


# ── Fixtures / helpers ──────────────────────────────────────────────────────────


@pytest_asyncio.fixture
async def consumer_factory(monkeypatch):
    """Repoint consumers at a fresh SQLite DB holding just the consumers table."""
    engine = create_async_engine(
        "sqlite+aiosqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    async with engine.begin() as conn:
        await conn.run_sync(LlmGatewayConsumer.__table__.create)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    monkeypatch.setattr(consumers, "_session_factory", lambda: factory)
    consumers.reset_cache()
    yield factory
    consumers.reset_cache()
    await engine.dispose()


class _DenyBucket:
    """Stub RateBucket that always denies, for the non-Redis unit paths."""

    def __init__(self, reason: str, retry_after_ms: int):
        self._reason = reason
        self._retry_after_ms = retry_after_ms

    async def check_and_consume(self, lane, rpm_limit, rpd_limit, now_ms=None):
        return RateDecision(
            allowed=False,
            reason=self._reason,
            retry_after_ms=self._retry_after_ms,
            rpm_used=rpm_limit,
            rpd_used=rpd_limit,
        )


class _AllowBucket:
    """Stub RateBucket that always allows and records the lanes it saw."""

    def __init__(self):
        self.lanes: list[str] = []

    async def check_and_consume(self, lane, rpm_limit, rpd_limit, now_ms=None):
        self.lanes.append(lane)
        return RateDecision(allowed=True, reason="", retry_after_ms=0, rpm_used=1, rpd_used=1)


def _client() -> httpx.AsyncClient:
    transport = httpx.ASGITransport(app=app_module.app)
    return httpx.AsyncClient(transport=transport, base_url="http://gateway.test")


def _dev(monkeypatch) -> None:
    monkeypatch.setattr(gateway_settings, "LLM_GATEWAY_AUTH_TOKEN", "")
    monkeypatch.setattr(gateway_settings, "ENVIRONMENT", "development")


# ── Key format ──────────────────────────────────────────────────────────────────


def test_mint_key_format():
    key = consumers.mint_key()
    assert key.startswith("lgw_")
    assert len(key) == 36  # "lgw_" + 32 hex
    body = key[4:]
    assert len(body) == 32 and all(c in "0123456789abcdef" for c in body)
    assert consumers.mint_key() != consumers.mint_key()


def test_hash_key_is_sha256_hex():
    assert consumers.hash_key("lgw_abc") == consumers.hash_key("lgw_abc")
    assert len(consumers.hash_key("lgw_abc")) == 64


# ── Admin CRUD ──────────────────────────────────────────────────────────────────


async def test_admin_create_returns_key_once_and_list_hides_hashes(consumer_factory, monkeypatch):
    _dev(monkeypatch)
    async with _client() as client:
        resp = await client.post(
            "/admin/consumers", json={"name": "acme", "rpm_limit": 12, "rpd_limit": 340}
        )
        assert resp.status_code == 201
        body = resp.json()
        assert set(body.keys()) == {"id", "name", "key"}
        assert body["name"] == "acme"
        assert body["key"].startswith("lgw_") and len(body["key"]) == 36

        list_resp = await client.get("/admin/consumers")
        assert list_resp.status_code == 200
        rows = list_resp.json()["consumers"]

    assert len(rows) == 1
    row = rows[0]
    assert row["id"] == body["id"]
    assert row == {
        "id": body["id"],
        "name": "acme",
        "rpm_limit": 12,
        "rpd_limit": 340,
        "enabled": True,
    }
    # The plaintext key and its hash must never appear in the listing.
    assert "key" not in row and "key_hash" not in row


async def test_admin_create_defaults_and_duplicate_name_conflict(consumer_factory, monkeypatch):
    _dev(monkeypatch)
    async with _client() as client:
        first = await client.post("/admin/consumers", json={"name": "dup"})
        assert first.status_code == 201
        # Defaults applied when limits omitted.
        rows = (await client.get("/admin/consumers")).json()["consumers"]
        assert rows[0]["rpm_limit"] == consumers.DEFAULT_RPM_LIMIT == 30
        assert rows[0]["rpd_limit"] == consumers.DEFAULT_RPD_LIMIT == 2000
        dup = await client.post("/admin/consumers", json={"name": "dup"})
    assert dup.status_code == 409


async def test_admin_create_rejects_blank_name_and_bad_limits(consumer_factory, monkeypatch):
    _dev(monkeypatch)
    async with _client() as client:
        assert (await client.post("/admin/consumers", json={"name": "  "})).status_code == 400
        bad = await client.post("/admin/consumers", json={"name": "x", "rpm_limit": 0})
    assert bad.status_code == 400


async def test_admin_patch_disable_and_limits(consumer_factory, monkeypatch):
    _dev(monkeypatch)
    async with _client() as client:
        cid = (await client.post("/admin/consumers", json={"name": "patchme"})).json()["id"]
        patch = await client.patch(
            f"/admin/consumers/{cid}", json={"enabled": False, "rpm_limit": 5}
        )
        assert patch.status_code == 200
        pbody = patch.json()
        assert pbody["enabled"] is False and pbody["rpm_limit"] == 5
        assert "key" not in pbody and "key_hash" not in pbody
        missing = await client.patch("/admin/consumers/nope", json={"enabled": True})
    assert missing.status_code == 404


async def test_admin_consumers_requires_token(monkeypatch):
    monkeypatch.setattr(gateway_settings, "LLM_GATEWAY_AUTH_TOKEN", "shared-secret")
    async with _client() as client:
        resp = await client.get("/admin/consumers")
    assert resp.status_code == 401


# ── Bearer authentication ───────────────────────────────────────────────────────


async def test_bearer_auth_resolves_consumer(consumer_factory):
    view, key = await consumers.create_consumer("resolve-me", rpm_limit=11, rpd_limit=222)
    consumer = await consumers.authenticate_bearer(key)
    assert consumer is not None
    assert consumer.id == view["id"]
    assert consumer.name == "resolve-me"
    assert consumer.rpm_limit == 11
    assert consumer.rpd_limit == 222
    assert consumer.enabled is True


async def test_unknown_key_is_rejected(consumer_factory):
    bogus = "lgw_" + "0" * 32
    assert await consumers.authenticate_bearer(bogus) is None
    auth = consumers.ConsumerAuth()
    with pytest.raises(HTTPException) as exc:
        await auth(authorization=f"Bearer {bogus}")
    assert exc.value.status_code == 401


async def test_missing_or_malformed_bearer_is_rejected(consumer_factory):
    auth = consumers.ConsumerAuth()
    for bad in (None, "", "Token abc", "Bearer", "Bearer   "):
        with pytest.raises(HTTPException) as exc:
            await auth(authorization=bad)
        assert exc.value.status_code == 401


async def test_disable_invalidates_cache_and_rejects(consumer_factory):
    view, key = await consumers.create_consumer("off")
    assert (await consumers.authenticate_bearer(key)) is not None  # populates the cache
    await consumers.update_consumer(view["id"], enabled=False)  # must invalidate the cache
    assert (await consumers.authenticate_bearer(key)) is None  # DB now says disabled
    auth = consumers.ConsumerAuth()
    with pytest.raises(HTTPException) as exc:
        await auth(authorization=f"Bearer {key}")
    assert exc.value.status_code == 401


async def test_positive_cache_skips_second_db_query(consumer_factory, monkeypatch):
    _view, key = await consumers.create_consumer("cached")
    calls = {"n": 0}
    real = consumers._session_factory  # the fixture's SQLite factory getter

    def counting():
        calls["n"] += 1
        return real()

    monkeypatch.setattr(consumers, "_session_factory", counting)
    first = await consumers.authenticate_bearer(key)
    second = await consumers.authenticate_bearer(key)
    assert first is not None and second == first
    # Second auth within the 60s TTL is served from the in-process cache: exactly
    # one DB round-trip total, so generation traffic adds no per-request DB hit.
    assert calls["n"] == 1


# ── Per-consumer rate limiting (429 + Retry-After) ──────────────────────────────


async def test_rpm_denial_returns_429_with_retry_after_header(consumer_factory, monkeypatch):
    _view, key = await consumers.create_consumer("busy")
    monkeypatch.setattr(consumers, "_rate_bucket", lambda: _DenyBucket("rpm", 1500))
    auth = consumers.ConsumerAuth()
    with pytest.raises(HTTPException) as exc:
        await auth(authorization=f"Bearer {key}")
    assert exc.value.status_code == 429
    # ceil(1500ms / 1000) == 2
    assert exc.value.headers["Retry-After"] == "2"


async def test_rpd_denial_uses_hour_fallback_retry_after(consumer_factory, monkeypatch):
    _view, key = await consumers.create_consumer("daily")
    # rpd denials surface retry_after_ms == -1; the dependency documents a 3600s
    # fallback rather than emitting a negative/zero Retry-After.
    monkeypatch.setattr(consumers, "_rate_bucket", lambda: _DenyBucket("rpd", -1))
    auth = consumers.ConsumerAuth()
    with pytest.raises(HTTPException) as exc:
        await auth(authorization=f"Bearer {key}")
    assert exc.value.status_code == 429
    assert exc.value.headers["Retry-After"] == "3600"


async def test_consumer_bucket_checked_before_any_provider_work(consumer_factory, monkeypatch):
    """Ordering pin: the consumer bucket is spent inside the dependency, so a
    denial short-circuits BEFORE the route body (the stand-in for provider work)
    ever runs — the stub pool records nothing."""
    _view, key = await consumers.create_consumer("orderpin")
    monkeypatch.setattr(consumers, "_rate_bucket", lambda: _DenyBucket("rpm", 1500))

    pool_calls = {"n": 0}
    app = FastAPI()

    @app.post("/t", dependencies=[Depends(consumers.ConsumerAuth())])
    async def _t():
        pool_calls["n"] += 1  # "provider work"
        return {"ok": True}

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t.test") as client:
        resp = await client.post("/t", headers={"Authorization": f"Bearer {key}"})

    assert resp.status_code == 429
    assert resp.headers["retry-after"] == "2"
    assert pool_calls["n"] == 0  # provider work never reached


async def test_lane_is_namespaced_per_consumer(consumer_factory, monkeypatch):
    view, key = await consumers.create_consumer("laned")
    bucket = _AllowBucket()
    monkeypatch.setattr(consumers, "_rate_bucket", lambda: bucket)
    auth = consumers.ConsumerAuth()
    await auth(authorization=f"Bearer {key}")
    assert bucket.lanes == [f"consumer:{view['id']}"]


@pytest.mark.redis
async def test_per_consumer_rpm_429_full_redis_path(consumer_factory, admission_redis, monkeypatch):
    redis_client, prefix = admission_redis
    view, key = await consumers.create_consumer("redis-limited", rpm_limit=2, rpd_limit=100)
    bucket = RateBucket(redis_client, key_prefix=prefix)
    monkeypatch.setattr(consumers, "_rate_bucket", lambda: bucket)
    auth = consumers.ConsumerAuth()

    # rpm_limit=2: the first two spend the lane, the third is denied.
    assert (await auth(authorization=f"Bearer {key}")).id == view["id"]
    assert (await auth(authorization=f"Bearer {key}")).id == view["id"]
    with pytest.raises(HTTPException) as exc:
        await auth(authorization=f"Bearer {key}")
    assert exc.value.status_code == 429
    assert exc.value.detail == "consumer rate limit exceeded"
    assert int(exc.value.headers["Retry-After"]) >= 1
