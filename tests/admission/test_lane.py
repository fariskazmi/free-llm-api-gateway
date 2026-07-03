"""Smoke test for the real-Redis test lane.

Proves the `admission_redis` fixture actually talks to a live Redis (Lua
scripting, atomic CAS, etc. all need this — see conftest.py docstring) and
that the marker/skip wiring works in both directions:
  - REDIS_TEST_URL set -> this test runs and passes.
  - REDIS_TEST_URL unset -> this test (and the whole package) is skipped.
"""

import pytest


@pytest.mark.redis
async def test_admission_redis_set_get_roundtrip(admission_redis):
    client, prefix = admission_redis
    key = f"{prefix}:ping"

    await client.set(key, "pong")
    value = await client.get(key)

    assert value == "pong"
