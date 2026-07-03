import asyncio

import pytest

from llm_gateway.admission.breaker import DistributedBreaker

pytestmark = pytest.mark.redis
T0 = 1_700_000_000_000


async def test_threshold_non_rate_limit_failures_trips_breaker_one_short_does_not(admission_redis):
    client, prefix = admission_redis
    breaker = DistributedBreaker(
        client, prefix, failure_threshold=3, window_seconds=60, trip_seconds=30
    )
    for i in range(2):  # threshold - 1
        await breaker.record_failure("groq", kind="error", cooldown_seconds=None, now_ms=T0 + i)
    assert "groq" not in await breaker.blocked_lanes(["groq"])
    await breaker.record_failure("groq", kind="error", cooldown_seconds=None, now_ms=T0 + 2)
    assert "groq" in await breaker.blocked_lanes(["groq"])  # threshold reached


async def test_failures_outside_window_dont_count(admission_redis):
    client, prefix = admission_redis
    breaker = DistributedBreaker(
        client, prefix, failure_threshold=3, window_seconds=5, trip_seconds=30
    )
    await breaker.record_failure("groq", kind="error", cooldown_seconds=None, now_ms=T0)
    await breaker.record_failure("groq", kind="error", cooldown_seconds=None, now_ms=T0 + 1_000)
    # both entries are now outside the 5s window (cutoff = later - 5000ms)
    later = T0 + 8_000
    await breaker.record_failure("groq", kind="error", cooldown_seconds=None, now_ms=later)
    assert "groq" not in await breaker.blocked_lanes(["groq"])
    zkey = f"{prefix}:flog:groq"
    assert await client.zcard(zkey) == 1  # the two stale entries were trimmed


async def test_rate_limit_kind_sets_cooldown_but_never_trips(admission_redis):
    client, prefix = admission_redis
    # threshold=1: if a rate-limit failure were (incorrectly) counted, this
    # would trip on the very first call -- a strong negative control.
    breaker = DistributedBreaker(
        client, prefix, failure_threshold=1, window_seconds=60, trip_seconds=30
    )
    await breaker.record_failure("groq", kind="rate_limited", cooldown_seconds=5, now_ms=T0)
    assert "groq" in await breaker.blocked_lanes(["groq"])  # cooldown blocks it
    assert await client.zcard(f"{prefix}:flog:groq") == 0  # log never touched
    assert await client.exists(f"{prefix}:trip:groq") == 0  # breaker itself never tripped


async def test_record_success_clears_log_but_not_trip_or_cooldown(admission_redis):
    client, prefix = admission_redis
    breaker = DistributedBreaker(
        client, prefix, failure_threshold=3, window_seconds=60, trip_seconds=30
    )
    for i in range(3):
        await breaker.record_failure("groq", kind="error", cooldown_seconds=None, now_ms=T0 + i)
    await breaker.record_failure(
        "groq", kind="rate_limited", cooldown_seconds=5, now_ms=T0 + 3
    )
    flog_key, trip_key, cool_key = (
        f"{prefix}:flog:groq", f"{prefix}:trip:groq", f"{prefix}:cool:groq",
    )
    assert await client.zcard(flog_key) == 3
    assert await client.exists(trip_key) == 1
    assert await client.exists(cool_key) == 1

    await breaker.record_success("groq")

    assert await client.zcard(flog_key) == 0  # rolling log cleared
    assert await client.exists(trip_key) == 1  # trip left alone (expires naturally)
    assert await client.exists(cool_key) == 1  # cooldown left alone (expires naturally)
    assert "groq" in await breaker.blocked_lanes(["groq"])  # still blocked via the trip

    # subsequent failures need the full threshold again -- the log was reset
    await breaker.record_failure("groq", kind="error", cooldown_seconds=None, now_ms=T0 + 5)
    await breaker.record_failure("groq", kind="error", cooldown_seconds=None, now_ms=T0 + 6)
    assert await client.zcard(flog_key) == 2  # not yet back at threshold=3


async def test_trip_auto_expires_after_trip_seconds(admission_redis):
    client, prefix = admission_redis
    breaker = DistributedBreaker(
        client, prefix, failure_threshold=1, window_seconds=60, trip_seconds=1
    )
    await breaker.record_failure("groq", kind="error", cooldown_seconds=None)  # real clock
    assert "groq" in await breaker.blocked_lanes(["groq"])
    await asyncio.sleep(1.2)
    assert "groq" not in await breaker.blocked_lanes(["groq"])


async def test_cooldown_blocks_for_exactly_its_duration(admission_redis):
    client, prefix = admission_redis
    breaker = DistributedBreaker(
        client, prefix, failure_threshold=100, window_seconds=60, trip_seconds=30
    )
    await breaker.record_failure("groq", kind="rate_limited", cooldown_seconds=1)  # real clock
    assert "groq" in await breaker.blocked_lanes(["groq"])
    await asyncio.sleep(1.2)
    assert "groq" not in await breaker.blocked_lanes(["groq"])


async def test_cooldown_never_shrinks(admission_redis):
    """Ban vector: `quota_exhausted` sets an 86400s cooldown; a racing
    `rate_limited` write (e.g. from another replica) sets 75s. A plain
    `SET ... EX` is last-write-wins and would free the lane back into
    rotation ~86325s before the provider's real quota reset -- keep-max
    semantics are required so a shorter cooldown can never shrink a
    longer one already in flight."""
    client, prefix = admission_redis
    breaker = DistributedBreaker(
        client, prefix, failure_threshold=100, window_seconds=60, trip_seconds=30
    )
    await breaker.record_failure("gemini", kind="quota_exhausted", cooldown_seconds=86400)
    await breaker.record_failure("gemini", kind="rate_limited", cooldown_seconds=75)
    assert await client.ttl(f"{prefix}:cool:gemini") > 1000  # today fails: ttl ~= 75

    # and a LONGER later cooldown still extends:
    await breaker.record_failure("lane2", kind="rate_limited", cooldown_seconds=60)
    await breaker.record_failure("lane2", kind="quota_exhausted", cooldown_seconds=7200)
    assert await client.ttl(f"{prefix}:cool:lane2") > 6000


async def test_cooldown_never_shrinks_a_no_expiry_key(admission_redis):
    """PTTL == -1 (no expiry) is already-max: a finite cooldown must not replace it."""
    client, prefix = admission_redis
    breaker = DistributedBreaker(
        client, prefix, failure_threshold=100, window_seconds=60, trip_seconds=30
    )
    cool_key = f"{prefix}:cool:frozen-lane"
    await client.set(cool_key, 1)  # no EX -> PTTL == -1
    await breaker.record_failure("frozen-lane", kind="rate_limited", cooldown_seconds=75)
    assert await client.pttl(cool_key) == -1  # untouched
    assert "frozen-lane" in await breaker.blocked_lanes(["frozen-lane"])


async def test_failure_exactly_at_window_boundary_is_trimmed(admission_redis):
    """ZREMRANGEBYSCORE's upper bound is inclusive, so a failure scored
    at exactly `now - window_ms` is trimmed -- not counted -- by the
    *next* record_failure call at that boundary `now`."""
    client, prefix = admission_redis
    breaker = DistributedBreaker(
        client, prefix, failure_threshold=3, window_seconds=60, trip_seconds=30
    )
    for _ in range(2):  # threshold - 1, both scored at exactly T0
        await breaker.record_failure("groq", kind="error", cooldown_seconds=None, now_ms=T0)
    window_ms = 60 * 1000
    # cutoff for this call = (T0 + window_ms) - window_ms == T0 (inclusive bound)
    await breaker.record_failure(
        "groq", kind="error", cooldown_seconds=None, now_ms=T0 + window_ms
    )
    assert "groq" not in await breaker.blocked_lanes(["groq"])  # the two T0 entries fell out
    assert await client.zcard(f"{prefix}:flog:groq") == 1  # only the boundary call's own entry


async def _seed_mixed_lane_states(breaker):
    """lane0: tripped only; lane1: cooldown only; lane2: both; lanes3..11: clean."""
    lanes = [f"lane{i}" for i in range(12)]
    await breaker.record_failure(lanes[0], kind="error", cooldown_seconds=None, now_ms=T0)
    await breaker.record_failure(lanes[0], kind="error", cooldown_seconds=None, now_ms=T0 + 1)
    await breaker.record_failure(lanes[1], kind="rate_limited", cooldown_seconds=30, now_ms=T0)
    await breaker.record_failure(lanes[2], kind="error", cooldown_seconds=None, now_ms=T0)
    await breaker.record_failure(lanes[2], kind="error", cooldown_seconds=None, now_ms=T0 + 1)
    await breaker.record_failure(lanes[2], kind="rate_limited", cooldown_seconds=30, now_ms=T0 + 2)
    return lanes


async def test_blocked_lanes_batches_twelve_lanes_in_one_round_trip(admission_redis, monkeypatch):
    client, prefix = admission_redis
    breaker = DistributedBreaker(
        client, prefix, failure_threshold=2, window_seconds=60, trip_seconds=30
    )
    lanes = await _seed_mixed_lane_states(breaker)

    real_pipeline = client.pipeline
    calls = {"pipelines": 0, "executes": 0, "stack_len": None}

    def spy_pipeline(*a, **kw):
        calls["pipelines"] += 1
        pipe = real_pipeline(*a, **kw)
        real_execute = pipe.execute

        async def counting_execute(*ea, **ek):
            calls["executes"] += 1
            calls["stack_len"] = len(pipe.command_stack)
            return await real_execute(*ea, **ek)

        pipe.execute = counting_execute
        return pipe

    monkeypatch.setattr(client, "pipeline", spy_pipeline)

    blocked = await breaker.blocked_lanes(lanes)

    assert blocked == {lanes[0], lanes[1], lanes[2]}
    assert calls["pipelines"] == 1  # one pipeline for the whole candidate walk
    assert calls["executes"] == 1  # one round trip, not one per lane
    assert calls["stack_len"] == 24  # 12 lanes x (trip EXISTS + cool EXISTS)


async def test_blocked_lanes_mutates_nothing(admission_redis):
    client, prefix = admission_redis
    breaker = DistributedBreaker(
        client, prefix, failure_threshold=2, window_seconds=60, trip_seconds=30
    )
    lanes = await _seed_mixed_lane_states(breaker)
    keys_before = sorted([k async for k in client.scan_iter(f"{prefix}:*")])

    await breaker.blocked_lanes(lanes)
    await breaker.blocked_lanes(["lane-never-seen-before"])  # a pure no-op query too

    keys_after = sorted([k async for k in client.scan_iter(f"{prefix}:*")])
    assert keys_after == keys_before  # a read-only query mutates nothing


async def test_blocked_lanes_empty_list_returns_empty_set_without_error(admission_redis):
    client, prefix = admission_redis
    breaker = DistributedBreaker(
        client, prefix, failure_threshold=2, window_seconds=60, trip_seconds=30
    )
    assert await breaker.blocked_lanes([]) == set()


async def test_concurrent_burst_trips_exactly_once_and_loses_no_failures(admission_redis):
    client, prefix = admission_redis
    breaker = DistributedBreaker(
        client, prefix, failure_threshold=5, window_seconds=60, trip_seconds=30
    )
    await asyncio.gather(*[
        breaker.record_failure("burst", kind="error", cooldown_seconds=None) for _ in range(20)
    ])
    flog_key, trip_key = f"{prefix}:flog:burst", f"{prefix}:trip:burst"
    assert await client.zcard(flog_key) == 20  # no lost writes despite the race
    assert await client.exists(trip_key) == 1  # tripped -- exactly one trip key, set once
    ttl = await client.ttl(trip_key)
    assert 0 < ttl <= 30  # a sane EX, not immortal and not already gone
    assert "burst" in await breaker.blocked_lanes(["burst"])
