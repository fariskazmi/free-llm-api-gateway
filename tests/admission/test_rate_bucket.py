import asyncio

import pytest

from llm_gateway.admission.rate_bucket import RateBucket

pytestmark = pytest.mark.redis
T0 = 1_700_000_000_000


async def test_allows_until_rpm_then_blocks_with_retry_after(admission_redis):
    client, prefix = admission_redis
    bucket = RateBucket(client, key_prefix=prefix)
    for i in range(3):
        d = await bucket.check_and_consume("groq", rpm_limit=3, rpd_limit=100, now_ms=T0 + i)
        assert d.allowed
    d = await bucket.check_and_consume("groq", rpm_limit=3, rpd_limit=100, now_ms=T0 + 10)
    assert not d.allowed and d.reason == "rpm"
    assert 0 < d.retry_after_ms <= 60_000


async def test_rpm_window_slides(admission_redis):
    client, prefix = admission_redis
    bucket = RateBucket(client, key_prefix=prefix)
    await bucket.check_and_consume("groq", 1, 100, now_ms=T0)
    blocked = await bucket.check_and_consume("groq", 1, 100, now_ms=T0 + 59_000)
    assert not blocked.allowed
    allowed = await bucket.check_and_consume("groq", 1, 100, now_ms=T0 + 61_000)
    assert allowed.allowed


async def test_rpd_blocks_for_rest_of_day(admission_redis):
    client, prefix = admission_redis
    bucket = RateBucket(client, key_prefix=prefix)
    for _ in range(2):
        await bucket.check_and_consume("gemini", 100, 2, now_ms=T0)
    d = await bucket.check_and_consume("gemini", 100, 2, now_ms=T0)
    assert not d.allowed and d.reason == "rpd" and d.retry_after_ms == -1


async def test_concurrent_burst_never_overshoots(admission_redis):
    client, prefix = admission_redis
    bucket = RateBucket(client, key_prefix=prefix)
    results = await asyncio.gather(*[
        bucket.check_and_consume("burst", rpm_limit=5, rpd_limit=100) for _ in range(50)
    ])
    assert sum(1 for r in results if r.allowed) == 5


async def test_lanes_are_isolated(admission_redis):
    client, prefix = admission_redis
    bucket = RateBucket(client, key_prefix=prefix)
    await bucket.check_and_consume("groq:cred-aaa", 1, 10, now_ms=T0)
    d = await bucket.check_and_consume("groq:cred-bbb", 1, 10, now_ms=T0)
    assert d.allowed


async def test_zero_rpm_limit_denies_cleanly_without_error(admission_redis):
    client, prefix = admission_redis
    bucket = RateBucket(client, key_prefix=prefix)
    d = await bucket.check_and_consume("disabled-lane", rpm_limit=0, rpd_limit=100, now_ms=T0)
    assert not d.allowed and d.reason == "rpm"
    assert d.retry_after_ms == 60_000
    # and rpd_limit=0 path stays a clean -1 deny
    d2 = await bucket.check_and_consume("disabled-lane2", rpm_limit=5, rpd_limit=0, now_ms=T0)
    assert not d2.allowed and d2.reason == "rpd" and d2.retry_after_ms == -1


async def test_deny_consumes_nothing(admission_redis):
    client, prefix = admission_redis
    bucket = RateBucket(client, key_prefix=prefix)
    # fill rpm to the limit
    await bucket.check_and_consume("lane", 1, 100, now_ms=T0)
    denied = await bucket.check_and_consume("lane", 1, 100, now_ms=T0 + 5)
    assert not denied.allowed
    # rpm-deny consumed nothing: ZCARD still 1, rpd counter still 1
    assert denied.rpm_used == 1 and denied.rpd_used == 1
    zkey = f"{prefix}:rpm:lane"
    assert await client.zcard(zkey) == 1
    day = (T0 + 5) // 1000 // 86_400
    assert int(await client.get(f"{prefix}:rpd:lane:{day}") or 0) == 1
    # rpd-deny consumed nothing either: use a fresh lane with rpd exhausted
    await bucket.check_and_consume("lane2", 100, 1, now_ms=T0)
    denied2 = await bucket.check_and_consume("lane2", 100, 1, now_ms=T0 + 5)
    assert not denied2.allowed and denied2.reason == "rpd"
    assert await client.zcard(f"{prefix}:rpm:lane2") == 1  # no new member added on deny
