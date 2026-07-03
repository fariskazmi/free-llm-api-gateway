"""Real-Redis test lane for admission-control primitives.

Admission primitives (P1 Tasks 2-4) are Lua-atomic; `AsyncMock` redis can't
exercise real Lua/CAS semantics. This fixture connects to a real Redis
(REDIS_TEST_URL) on a dedicated logical DB (compose default: DB 9, app uses
DB 0) and skips cleanly when that env var is not set — mirrors the existing
`postgres` marker/fixture pattern in tests/conftest.py.
"""

import os
import uuid

import pytest
import redis.asyncio as aioredis

REDIS_TEST_URL = os.environ.get("REDIS_TEST_URL", "")


@pytest.fixture
async def admission_redis():
    if not REDIS_TEST_URL:
        pytest.skip("REDIS_TEST_URL not set")
    client = aioredis.from_url(REDIS_TEST_URL, decode_responses=True)
    prefix = f"test:{uuid.uuid4().hex[:8]}"
    yield client, prefix
    keys = [k async for k in client.scan_iter(f"{prefix}*")]
    if keys:
        await client.delete(*keys)
    await client.aclose()
