"""Tests for DB-backed durable runtime state (``llm_gateway/infra/durable_runtime.py``).

Ported from motorcyclegearpicker's ``backend/tests/services/test_durable_runtime_state.py``
(which tested the pre-split ``src.services.durable_runtime`` this module was copied
verbatim from in Task G1) -- that file lived outside ``backend/tests/llm_gateway/``,
so Task G2's directory copy never picked it up, leaving the newly-reimplemented
``llm_gateway/infra`` host layer with zero test coverage. Hermetic: an in-memory
SQLite engine stands in for Postgres and is injected via ``session_factory`` on
every call, so this needs no real database (mirrors ``tests/service/test_consumers.py``'s
own in-memory-SQLite pattern) -- see ``tests/test_durable_runtime_postgres.py`` for
the companion real-Postgres round trip.
"""

from datetime import datetime, timezone

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine


@pytest.fixture
async def durable_session_factory(monkeypatch):
    from llm_gateway.infra.models import (
        AiAdminAlert,
        AiGenerationMetricAggregate,
        AiGenerationMetricEvent,
        RuntimeCounter,
        RuntimeState,
    )
    from llm_gateway.infra import durable_runtime

    engine = create_async_engine("sqlite+aiosqlite:///:memory:", echo=False)
    async with engine.begin() as conn:
        await conn.run_sync(RuntimeState.__table__.create)
        await conn.run_sync(RuntimeCounter.__table__.create)
        await conn.run_sync(AiGenerationMetricEvent.__table__.create)
        await conn.run_sync(AiGenerationMetricAggregate.__table__.create)
        await conn.run_sync(AiAdminAlert.__table__.create)

    monkeypatch.setattr(durable_runtime.settings, "DURABLE_STATE_ENABLED", True)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    yield factory
    await engine.dispose()


async def test_runtime_state_round_trips_json_payload(durable_session_factory):
    from llm_gateway.infra.durable_runtime import get_runtime_state, set_runtime_state

    assert await set_runtime_state(
        "admin:ai-provider-probe-all:task-1",
        {"status": "completed", "results": [{"provider": "gemini", "ok": True}]},
        session_factory=durable_session_factory,
    )

    payload = await get_runtime_state(
        "admin:ai-provider-probe-all:task-1",
        session_factory=durable_session_factory,
    )

    assert payload == {"status": "completed", "results": [{"provider": "gemini", "ok": True}]}


async def test_runtime_counter_survives_increment_reads(durable_session_factory):
    from llm_gateway.infra.durable_runtime import get_runtime_counter, increment_runtime_counter

    assert await increment_runtime_counter(
        "products:list:version",
        session_factory=durable_session_factory,
    ) == 1
    assert await increment_runtime_counter(
        "products:list:version",
        amount=4,
        session_factory=durable_session_factory,
    ) == 5

    assert await get_runtime_counter(
        "products:list:version",
        session_factory=durable_session_factory,
    ) == 5


async def test_ai_generation_metrics_persist_events_and_aggregates(durable_session_factory):
    from llm_gateway.infra.durable_runtime import (
        load_ai_generation_metrics,
        record_ai_generation_metric,
    )

    await record_ai_generation_metric(
        provider="gemini",
        model="gemini-test",
        schema_name="ProductSchema",
        feature_name="product_enrichment",
        routing_profile="product_enrichment",
        requested_capabilities={"json_prompt"},
        structured_output_mode="json_prompt",
        fallback_rank=1,
        failure_kind=None,
        cooldown_until=None,
        quota_headers={"x-ratelimit-remaining": "9"},
        success=True,
        duration_ms=125.5,
        error=None,
        session_factory=durable_session_factory,
    )

    metrics = await load_ai_generation_metrics(
        configured_by_provider={"gemini": True},
        providers=("gemini", "openrouter"),
        session_factory=durable_session_factory,
    )

    assert metrics is not None
    assert metrics["source"] == "database"
    assert metrics["total_requests"] == 1
    assert metrics["total_successes"] == 1
    assert metrics["average_duration_ms"] == 125.5
    assert metrics["providers"][0]["provider"] == "gemini"
    assert metrics["providers"][0]["requests"] == 1
    assert metrics["recent_events"][0]["provider"] == "gemini"
    assert metrics["recent_events"][0]["schema_name"] == "ProductSchema"


async def test_ai_alert_acknowledgement_is_durable(durable_session_factory):
    from llm_gateway.infra.durable_runtime import (
        acknowledge_ai_alert,
        list_ai_alerts,
        persist_ai_alert,
    )

    alert = {
        "id": "repeated_failure:gemini:model:1234:abc",
        "type": "repeated_failure",
        "provider": "gemini",
        "model": "model",
        "error": "boom",
        "timestamp": datetime.now(timezone.utc).timestamp(),
        "acknowledged": False,
    }

    assert await persist_ai_alert(alert, session_factory=durable_session_factory)
    assert (await list_ai_alerts(session_factory=durable_session_factory))[0]["acknowledged"] is False

    assert await acknowledge_ai_alert(
        alert["id"],
        session_factory=durable_session_factory,
    )

    assert (await list_ai_alerts(session_factory=durable_session_factory))[0]["acknowledged"] is True


async def test_persisting_active_ai_alert_does_not_clear_acknowledgement(durable_session_factory):
    from llm_gateway.infra.durable_runtime import (
        acknowledge_ai_alert,
        list_ai_alerts,
        persist_ai_alert,
    )

    alert = {
        "id": "all_exhausted:all:*:stable",
        "type": "all_exhausted",
        "provider": "all",
        "model": "*",
        "error": "No AI models available across any configured provider",
        "timestamp": 1000.0,
        "acknowledged": False,
    }

    assert await persist_ai_alert(alert, session_factory=durable_session_factory)
    assert await acknowledge_ai_alert(alert["id"], session_factory=durable_session_factory)

    refreshed_alert = {**alert, "timestamp": 1010.0, "acknowledged": False}
    assert await persist_ai_alert(refreshed_alert, session_factory=durable_session_factory)

    [persisted] = await list_ai_alerts(session_factory=durable_session_factory)
    assert persisted["acknowledged"] is True
    assert persisted["timestamp"] == 1010.0


async def test_ai_alert_listing_groups_duplicate_signatures(durable_session_factory):
    from llm_gateway.infra.durable_runtime import list_ai_alerts, persist_ai_alert

    duplicate_error = "nvidia:google/gemma-3n-e2b-it: ReadTimeout"
    for alert in (
        {
            "id": "all_exhausted:all:*:1000:old",
            "type": "all_exhausted",
            "provider": "all",
            "model": "*",
            "error": duplicate_error,
            "timestamp": 1000.0,
            "acknowledged": False,
        },
        {
            "id": "all_exhausted:all:*:1010:new",
            "type": "all_exhausted",
            "provider": "all",
            "model": "*",
            "error": duplicate_error,
            "timestamp": 1010.0,
            "acknowledged": False,
        },
        {
            "id": "all_exhausted:all:*:1020:other",
            "type": "all_exhausted",
            "provider": "all",
            "model": "*",
            "error": "No AI models available across any configured provider",
            "timestamp": 1020.0,
            "acknowledged": False,
        },
    ):
        assert await persist_ai_alert(alert, session_factory=durable_session_factory)

    alerts = await list_ai_alerts(session_factory=durable_session_factory)

    assert [alert["error"] for alert in alerts] == [
        "No AI models available across any configured provider",
        duplicate_error,
    ]
    duplicate = alerts[1]
    assert duplicate["id"] == "all_exhausted:all:*:1010:new"
    assert duplicate["timestamp"] == 1010.0
    assert duplicate["duplicate_count"] == 2
