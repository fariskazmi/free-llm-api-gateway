"""Real-Redis test lane for the control plane's leader lock / job scheduling.

Mirrors tests/admission/conftest.py: connects to REDIS_TEST_URL on a
dedicated logical DB and skips cleanly when that env var is unset. Every key the
tests create is namespaced under a unique ``prefix`` and torn down afterwards.
"""

import os
import uuid

import pytest
import redis.asyncio as aioredis

REDIS_TEST_URL = os.environ.get("REDIS_TEST_URL", "")


@pytest.fixture
async def control_redis():
    if not REDIS_TEST_URL:
        pytest.skip("REDIS_TEST_URL not set")
    client = aioredis.from_url(REDIS_TEST_URL, decode_responses=True)
    prefix = f"test:{uuid.uuid4().hex[:8]}"
    yield client, prefix
    keys = [k async for k in client.scan_iter(f"{prefix}*")]
    if keys:
        await client.delete(*keys)
    await client.aclose()


@pytest.fixture
async def admission_redis():
    """Real-Redis lane for the consumer rate-limit (RateBucket) full path.

    Mirrors tests/admission/conftest.py so the P2.1 consumer bucket
    can be exercised against real Lua/CAS semantics; skips when REDIS_TEST_URL is
    unset. Every key is namespaced under a unique prefix and torn down after.
    """
    if not REDIS_TEST_URL:
        pytest.skip("REDIS_TEST_URL not set")
    client = aioredis.from_url(REDIS_TEST_URL, decode_responses=True)
    prefix = f"test:{uuid.uuid4().hex[:8]}"
    yield client, prefix
    keys = [k async for k in client.scan_iter(f"{prefix}*")]
    if keys:
        await client.delete(*keys)
    await client.aclose()
