import asyncio

import pytest

from llm_gateway.admission.leases import Lease, LeaseManager

pytestmark = pytest.mark.redis
T0 = 1_700_000_000_000


async def test_acquire_until_limit_blocks(admission_redis):
    client, prefix = admission_redis
    mgr = LeaseManager(client, key_prefix=prefix, ttl_ms=30_000)
    limit = 3
    leases = [await mgr.acquire("groq", limit=limit, now_ms=T0 + i) for i in range(limit)]
    assert all(lease is not None for lease in leases)
    assert await mgr.acquire("groq", limit=limit, now_ms=T0 + limit) is None


async def test_release_frees_a_slot(admission_redis):
    client, prefix = admission_redis
    mgr = LeaseManager(client, key_prefix=prefix, ttl_ms=30_000)
    lease = await mgr.acquire("groq", limit=1, now_ms=T0)
    assert lease is not None
    assert await mgr.acquire("groq", limit=1, now_ms=T0 + 1) is None
    await mgr.release(lease)
    assert await mgr.acquire("groq", limit=1, now_ms=T0 + 2) is not None


async def test_sigkilled_holder_frees_slot_after_ttl(admission_redis):
    client, prefix = admission_redis
    mgr = LeaseManager(client, key_prefix=prefix, ttl_ms=5_000)
    lease = await mgr.acquire("groq", limit=1, now_ms=T0)
    assert lease is not None
    assert await mgr.acquire("groq", limit=1, now_ms=T0 + 4_999) is None
    recovered = await mgr.acquire("groq", limit=1, now_ms=T0 + 5_001)  # holder never renewed
    assert recovered is not None


async def test_renew_extends_the_deadline(admission_redis):
    client, prefix = admission_redis
    mgr = LeaseManager(client, key_prefix=prefix, ttl_ms=5_000)
    lease = await mgr.acquire("groq", limit=1, now_ms=T0)
    assert lease is not None
    assert await mgr.renew(lease, now_ms=T0 + 3_000)  # new deadline = T0 + 3_000 + 5_000
    # the *original* deadline (T0 + 5_000) has passed, but renewal pushed it to
    # T0 + 8_000, so the slot is still held at old-deadline + 1
    assert await mgr.acquire("groq", limit=1, now_ms=T0 + 5_001) is None
    # past the *new* deadline, the slot is finally recoverable
    assert await mgr.acquire("groq", limit=1, now_ms=T0 + 8_001) is not None


async def test_renew_of_expired_or_foreign_token_returns_false(admission_redis):
    client, prefix = admission_redis
    mgr = LeaseManager(client, key_prefix=prefix, ttl_ms=5_000)
    lease = await mgr.acquire("groq", limit=1, now_ms=T0)
    assert lease is not None
    # simulate the member already having been reaped (e.g. by another acquire()
    # or active() call after the deadline passed) -- the holder's permit is gone
    await client.zrem(f"{prefix}:lease:groq", lease.token)
    assert not await mgr.renew(lease, now_ms=T0 + 1_000)
    # a token that was never acquired at all is equally a lost-lease signal
    foreign = Lease(lane="groq", token="never-acquired", deadline_ms=0)
    assert not await mgr.renew(foreign, now_ms=T0)


async def test_fifty_way_gather_grants_exactly_the_limit(admission_redis):
    client, prefix = admission_redis
    mgr = LeaseManager(client, key_prefix=prefix, ttl_ms=30_000)
    results = await asyncio.gather(*[mgr.acquire("burst", limit=2) for _ in range(50)])
    assert sum(1 for r in results if r is not None) == 2


async def test_tokens_are_unique_across_grants(admission_redis):
    client, prefix = admission_redis
    mgr = LeaseManager(client, key_prefix=prefix, ttl_ms=30_000)
    leases = [await mgr.acquire("groq", limit=10, now_ms=T0 + i) for i in range(10)]
    tokens = [lease.token for lease in leases if lease is not None]
    assert len(tokens) == 10
    assert len(set(tokens)) == 10


async def test_holding_yields_none_when_lane_full(admission_redis):
    client, prefix = admission_redis
    mgr = LeaseManager(client, key_prefix=prefix, ttl_ms=5_000)
    held = await mgr.acquire("groq", limit=1)  # real clock: occupies the only slot
    assert held is not None
    async with mgr.holding("groq", limit=1, renew_every_ms=1_000) as lease:
        assert lease is None


async def test_holding_renews_in_background_and_releases_on_exit(admission_redis):
    client, prefix = admission_redis
    mgr = LeaseManager(client, key_prefix=prefix, ttl_ms=300)
    zkey = f"{prefix}:lease:groq"
    async with mgr.holding("groq", limit=1, renew_every_ms=100) as lease:
        assert lease is not None
        await asyncio.sleep(0.5)  # > ttl_ms: only survives if background renewal ran
        assert await client.zcard(zkey) == 1
        assert await mgr.acquire("groq", limit=1) is None  # still held, real clock
    # released on exit
    assert await client.zcard(zkey) == 0
    assert await mgr.acquire("groq", limit=1) is not None


async def test_deny_mutates_nothing(admission_redis):
    client, prefix = admission_redis
    mgr = LeaseManager(client, key_prefix=prefix, ttl_ms=5_000)
    lease = await mgr.acquire("groq", limit=1, now_ms=T0)
    assert lease is not None
    zkey = f"{prefix}:lease:groq"
    assert await mgr.acquire("groq", limit=1, now_ms=T0 + 10) is None
    # denied acquire added no member: same single token, same count
    assert await client.zcard(zkey) == 1
    assert await client.zrange(zkey, 0, -1) == [lease.token]


async def test_active_counts_live_leases_and_reaps_expired(admission_redis):
    client, prefix = admission_redis
    mgr = LeaseManager(client, key_prefix=prefix, ttl_ms=5_000)
    await mgr.acquire("groq", limit=5, now_ms=T0)
    await mgr.acquire("groq", limit=5, now_ms=T0 + 1)
    assert await mgr.active("groq", now_ms=T0 + 2) == 2
    assert await mgr.active("groq", now_ms=T0 + 5_001) == 0  # both past deadline, reaped


async def test_long_lived_renewal_survives_key_ttl_window(admission_redis):
    """A live holder renewing past the key-TTL window must not lose its lease.
    Regression: _RENEW must refresh the lane key's PEXPIRE like _ACQUIRE does."""
    client, prefix = admission_redis
    mgr = LeaseManager(client, key_prefix=prefix, ttl_ms=200)  # key TTL floor = 60s, so prove via PTTL instead of waiting
    lease = await mgr.acquire("lane", limit=1, now_ms=T0)
    assert lease is not None
    # burn most of the key TTL artificially: force a short PTTL, then renew must restore it
    zkey = f"{prefix}:lease:lane"
    await client.pexpire(zkey, 500)  # simulate the key nearing hard expiry
    assert await mgr.renew(lease, now_ms=T0 + 100)
    assert await client.pttl(zkey) > 500  # renew refreshed the key TTL (>= floor)


async def test_holding_survives_transient_renew_error(admission_redis, monkeypatch):
    """A transient renew() failure (e.g. a Redis blip) must not kill the
    background renewal loop -- it logs the error and retries on the next
    tick, so a still-live holder doesn't silently lose protection."""
    client, prefix = admission_redis
    mgr = LeaseManager(client, key_prefix=prefix, ttl_ms=5_000)
    zkey = f"{prefix}:lease:groq"
    real_renew = mgr.renew
    calls = {"n": 0}

    async def flaky_renew(lease):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ConnectionError("simulated transient redis error")
        return await real_renew(lease)

    monkeypatch.setattr(mgr, "renew", flaky_renew)

    async with mgr.holding("groq", limit=1, renew_every_ms=40) as lease:
        assert lease is not None
        await asyncio.sleep(0.15)  # several ticks: 1st errors, later ones succeed
        assert await client.zscore(zkey, lease.token) is not None
    # no exception escaped the `async with`, and the loop actually kept
    # retrying rather than swallowing the error and stopping
    assert calls["n"] >= 2


async def test_holding_stops_renewing_after_lost_lease(admission_redis, monkeypatch):
    """renew() returning False means the lease is confirmed gone (reaped,
    stolen, or otherwise lost) -- further renews are doomed by construction,
    so the loop must stop and fire on_lost exactly once instead of
    hammering doomed renews forever."""
    client, prefix = admission_redis
    mgr = LeaseManager(client, key_prefix=prefix, ttl_ms=5_000)
    calls = {"n": 0}

    async def always_false_renew(lease):
        calls["n"] += 1
        return False

    monkeypatch.setattr(mgr, "renew", always_false_renew)
    lost_calls = []

    async with mgr.holding(
        "groq", limit=1, renew_every_ms=25, on_lost=lambda: lost_calls.append(None)
    ) as lease:
        assert lease is not None
        await asyncio.sleep(0.09)  # several ticks' worth of time
        assert calls["n"] == 1  # only the first tick renews; loop then stops
        assert lost_calls == [None]  # on_lost fired exactly once
        calls_after_stop = calls["n"]
        await asyncio.sleep(0.075)  # >= 3 more ticks, if the loop were still running
        assert calls["n"] == calls_after_stop  # no further renew calls made

    assert lost_calls == [None]  # still exactly once after context exit


async def test_holding_releases_even_when_renew_task_died(admission_redis, monkeypatch):
    """Even when the background renewal loop keeps hitting a persistent
    error on every tick, release() must still run on exit and no exception
    may escape the `async with` -- a perpetually-erroring (but not dead)
    loop must not prevent normal, unmasked teardown."""
    client, prefix = admission_redis
    mgr = LeaseManager(client, key_prefix=prefix, ttl_ms=5_000)
    zkey = f"{prefix}:lease:groq"

    async def always_raise_renew(lease):
        raise ConnectionError("simulated persistent redis error")

    monkeypatch.setattr(mgr, "renew", always_raise_renew)

    async with mgr.holding("groq", limit=1, renew_every_ms=30) as lease:
        assert lease is not None
        await asyncio.sleep(0.1)  # several ticks, all erroring

    # exited with no exception escaping; release() still ran despite the
    # perpetually-failing renewal loop
    assert await client.zscore(zkey, lease.token) is None
    assert await client.zcard(zkey) == 0
