"""Real-Postgres round trip for the durable-state host functions (Task G3).

Every other DB-touching test in this suite (``tests/test_durable_runtime.py``,
``tests/service/test_consumers.py``) injects an in-memory SQLite
``session_factory`` and never opens the real ``DATABASE_URL``-configured engine
-- deliberately, for speed and hermeticity. That leaves one gap: nothing else
proves the *production* path (``llm_gateway.infra.db``'s real asyncpg engine
talking to the Alembic-migrated schema from ``alembic/versions/0001_initial.py``)
actually works. This is that proof -- the ``postgres``-marked lane referenced by
the pyproject.toml marker and by ``tests/conftest.py``'s comments.

Skips cleanly unless ``POSTGRES_TEST_DATABASE_URL`` or ``DATABASE_URL`` names a
reachable Postgres (mirrors the existing ``REDIS_TEST_URL``-gated pattern in
``tests/admission/conftest.py`` / ``tests/service/conftest.py``). Run
``alembic upgrade head`` against the target database first so the tables exist
(see the Task G3 report for the exact scratch-DB recipe). Every row is written
under a random per-run id/key, so re-running against a persistent scratch
database is safe and never collides with a previous run.
"""

import os
import time
import uuid

import pytest

pytestmark = pytest.mark.postgres


def _real_postgres_url() -> str | None:
    url = os.environ.get("POSTGRES_TEST_DATABASE_URL") or os.environ.get("DATABASE_URL")
    if not url or not url.startswith("postgresql"):
        return None
    return url


@pytest.fixture
async def real_session_factory(monkeypatch):
    url = _real_postgres_url()
    if url is None:
        pytest.skip("POSTGRES_TEST_DATABASE_URL/DATABASE_URL not set to a real Postgres")

    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

    from llm_gateway.infra import durable_runtime

    engine = create_async_engine(url, pool_pre_ping=True)
    try:
        async with engine.connect():
            pass
    except Exception as exc:
        await engine.dispose()
        pytest.skip(f"Postgres at {url!r} not reachable: {exc}")

    # _enabled() short-circuits True whenever an explicit session_factory is
    # passed (every call below does), but flip the flag too for parity with
    # the SQLite-backed fixture in tests/test_durable_runtime.py.
    monkeypatch.setattr(durable_runtime.settings, "DURABLE_STATE_ENABLED", True)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    yield factory
    await engine.dispose()


async def test_runtime_state_round_trips_against_real_postgres(real_session_factory):
    """Exercises the real asyncpg driver against ``runtime_states`` (a table
    shared with mgp's schema, per the repo-split plan) end to end."""
    from llm_gateway.infra.durable_runtime import get_runtime_state, set_runtime_state

    key = f"test:g3-severance-proof:{uuid.uuid4().hex}"
    payload = {"proof": "gateway owns its own Postgres schema", "n": 3}

    assert await set_runtime_state(key, payload, session_factory=real_session_factory)
    assert await get_runtime_state(key, session_factory=real_session_factory) == payload


async def test_ai_alert_round_trips_against_real_postgres(real_session_factory):
    """Same proof against ``ai_admin_alerts`` -- a gateway-EXCLUSIVE table (not
    shared with mgp), pinning that Task G1's Alembic migration produced a real
    schema the ORM layer can both write and read back."""
    from llm_gateway.infra.durable_runtime import list_ai_alerts, persist_ai_alert

    alert_id = f"g3_severance_proof:{uuid.uuid4().hex}"
    alert = {
        "id": alert_id,
        "type": "repeated_failure",
        "provider": "gemini",
        "model": "gemini-test",
        "error": "boom",
        # A live "now" timestamp -- list_ai_alerts orders DESC and caps at 50,
        # so a fixed low timestamp would eventually scroll off a scratch DB
        # that accumulates rows across repeated runs.
        "timestamp": time.time(),
        "acknowledged": False,
    }

    assert await persist_ai_alert(alert, session_factory=real_session_factory)
    alerts = await list_ai_alerts(session_factory=real_session_factory)
    assert any(a["id"] == alert_id for a in alerts)
