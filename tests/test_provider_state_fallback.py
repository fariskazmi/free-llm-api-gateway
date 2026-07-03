"""Provider state should recover from PostgreSQL when Redis is empty.

Ported from motorcyclegearpicker's ``backend/tests/workers/test_provider_state_database_fallback.py``
(pre-split ``src.workers.ai.provider_state``, copied verbatim into
``llm_gateway/engine/provider_state.py`` in Task G2) -- that file lived outside
``backend/tests/llm_gateway/``, so Task G2's directory copy never picked it up.
Fully mocked (the DB helpers are monkeypatched away), so this needs neither a
real database nor Redis.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock


async def test_provider_state_load_falls_back_to_database(monkeypatch):
    from llm_gateway.engine import provider_state
    from llm_gateway.engine.model_registry import AvailabilityStatus

    snapshot = provider_state.ProviderStateSnapshot(
        provider="openrouter",
        model_id="model:free",
        availability_status=AvailabilityStatus.RATE_LIMITED,
        failure_kind="rate_limited",
        failure_count=2,
        cooldown_until=1234.5,
    )

    async def fake_load_from_db(*, session_factory=None):
        assert session_factory is None
        return [snapshot]

    monkeypatch.setattr(provider_state, "load_provider_state_snapshots_from_db", fake_load_from_db)

    redis = SimpleNamespace(hgetall=AsyncMock(return_value={}), hset=AsyncMock(), expire=AsyncMock())

    loaded = await provider_state.load_provider_state_snapshots(redis, logger=SimpleNamespace(debug=lambda **_: None))

    assert loaded == [snapshot]
    redis.hset.assert_awaited_once()


async def test_provider_state_persists_database_before_redis(monkeypatch):
    from llm_gateway.engine import provider_state

    calls = []
    snapshot = provider_state.ProviderStateSnapshot(provider="gemini", model_id=None)

    async def fake_persist_to_db(snapshots, *, session_factory=None):
        calls.append(("db", snapshots))
        return True

    monkeypatch.setattr(provider_state, "persist_provider_state_snapshots_to_db", fake_persist_to_db)

    redis = SimpleNamespace(hset=AsyncMock(), expire=AsyncMock())

    await provider_state.persist_provider_state_snapshots(
        redis,
        [snapshot],
        logger=SimpleNamespace(debug=lambda **_: None),
    )

    assert calls == [("db", [snapshot])]
    redis.hset.assert_awaited_once()
