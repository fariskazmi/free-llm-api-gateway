"""Async database engine and session management."""

import asyncio
from threading import Lock

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy import event

from llm_gateway.infra.metrics import db_pool_checked_out
from llm_gateway.settings import gateway_settings as settings


def instrument_engine_pool(engine: AsyncEngine, label: str) -> None:
    """Track checked-out connections for a SQLAlchemy async engine."""
    sync_engine = getattr(engine, "sync_engine", None)
    pool = getattr(sync_engine, "pool", None)
    if pool is None:
        return
    marker = f"_mgp_metrics_instrumented_{label}"
    if getattr(pool, marker, False):
        return
    setattr(pool, marker, True)

    @event.listens_for(pool, "checkout")
    def _checkout(*_args) -> None:
        db_pool_checked_out.inc()

    @event.listens_for(pool, "checkin")
    def _checkin(*_args) -> None:
        db_pool_checked_out.dec()


def database_engine_options(app_settings=settings, *, worker: bool = False) -> dict:
    if worker:
        return {
            "pool_size": app_settings.WORKER_DB_POOL_SIZE,
            "max_overflow": app_settings.WORKER_DB_MAX_OVERFLOW,
            "pool_pre_ping": True,
            "echo": False,
        }
    return {
        "pool_size": app_settings.WEB_DB_POOL_SIZE,
        "max_overflow": app_settings.WEB_DB_MAX_OVERFLOW,
        "pool_pre_ping": True,
        "echo": False,
    }


engine = create_async_engine(
    settings.DATABASE_URL,
    **database_engine_options(settings, worker=False),
)
instrument_engine_pool(engine, "web")

async_session_factory = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,
)

_worker_engine_lock = Lock()
_worker_session_factories: dict[
    int, tuple[object, AsyncEngine, async_sessionmaker[AsyncSession]]
] = {}


def _dispose_engine_pool_sync(worker_engine: AsyncEngine) -> None:
    """Synchronously dispose an engine's underlying connection pool.

    Used to release a worker engine whose event loop has already been replaced.
    The async ``dispose()`` cannot be awaited here because it would run on the
    new loop while the pool's connections belong to the dead one, so the sync
    pool is disposed directly to return its sockets instead of leaking them.
    """
    sync_engine = getattr(worker_engine, "sync_engine", None)
    pool = getattr(sync_engine, "pool", None)
    if pool is None:
        return
    try:
        pool.dispose()
    except Exception:  # pragma: no cover - best-effort cleanup
        pass


def _evict_stale_worker_engines(current_loop_key: int) -> None:
    """Drop and dispose cached engines bound to a non-current event loop.

    The worker runs a single process-local loop at a time. When a new loop is
    created (its id differs from every cached key), any previously cached engine
    is bound to a loop that has been torn down. Disposing it here — rather than
    only at process shutdown — prevents orphaned connection pools from
    accumulating across loop restarts and avoids returning a session factory
    bound to a closed loop if ``id()`` is later reused. Caller must hold
    ``_worker_engine_lock``.
    """
    stale_keys = [key for key in _worker_session_factories if key != current_loop_key]
    for key in stale_keys:
        _stale_loop, stale_engine, _factory = _worker_session_factories.pop(key)
        _dispose_engine_pool_sync(stale_engine)


def get_worker_session_factory() -> async_sessionmaker[AsyncSession]:
    """Return a cached async session factory for the current worker event loop.

    Workers run async task bodies on a process-local event loop. Keeping one
    engine per loop avoids cross-loop connection reuse while preventing a new
    engine from being created for every task invocation.
    """
    try:
        loop = asyncio.get_running_loop()
        loop_key = id(loop)
    except RuntimeError:
        loop = None
        loop_key = 0

    with _worker_engine_lock:
        cached = _worker_session_factories.get(loop_key)
        if cached is not None:
            # Validate the cached entry is bound to the SAME loop object: CPython
            # id() == object address and can be REUSED after a loop is GC'd, so a
            # bare-id cache "hit" could otherwise return a factory bound to a dead
            # loop. On identity mismatch, dispose the stale entry and recreate.
            if cached[0] is loop:
                return cached[2]
            _worker_session_factories.pop(loop_key, None)
            _dispose_engine_pool_sync(cached[1])

        # A cache miss means we are on a loop we have never served before. Any
        # engines cached under other loop ids belong to loops that have since
        # been replaced; dispose them now instead of leaking them until shutdown.
        _evict_stale_worker_engines(loop_key)

        worker_engine = create_async_engine(
            settings.DATABASE_URL,
            **database_engine_options(settings, worker=True),
        )
        instrument_engine_pool(worker_engine, f"worker-{loop_key}")
        session_factory = async_sessionmaker(
            worker_engine,
            class_=AsyncSession,
            expire_on_commit=False,
        )
        _worker_session_factories[loop_key] = (loop, worker_engine, session_factory)
        return session_factory


async def dispose_worker_engines() -> None:
    """Dispose cached worker engines during worker process shutdown."""
    with _worker_engine_lock:
        engines = [engine for _loop, engine, _factory in _worker_session_factories.values()]
        _worker_session_factories.clear()

    for worker_engine in engines:
        await worker_engine.dispose()
