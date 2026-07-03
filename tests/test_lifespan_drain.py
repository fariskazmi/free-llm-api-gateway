"""Shutdown must flush model_pool's fire-and-forget background persists.

Regression coverage for P0.8: the pool has always exposed
``drain_background_persists`` (used by tests for deterministic assertions),
but nothing wired it into the app lifespan, so a real shutdown could drop
in-flight provider-state/health/metric writes.
"""

from unittest.mock import AsyncMock


async def test_lifespan_shutdown_drains_background_persists(monkeypatch):
    import src.main as main_module
    from llm_gateway.engine.model_pool_facade import model_pool

    # Startup side effects are exercised elsewhere (tests/api/test_startup.py);
    # stub them here to no-ops so this test hermetically covers only the
    # shutdown-drain behavior.
    logger = type(
        "StartupLogger",
        (),
        {
            "info": lambda self, *_args, **_kwargs: None,
            "warning": lambda self, *_args, **_kwargs: None,
        },
    )()
    monkeypatch.setattr(type(main_module.settings), "validate_for_startup", lambda self: None)
    monkeypatch.setattr(main_module, "setup_logging", lambda: None)
    monkeypatch.setattr(main_module, "get_logger", lambda _name: logger)
    monkeypatch.setattr(main_module, "seed_default_data", AsyncMock())
    monkeypatch.setattr(main_module, "bootstrap_ai_provider_inventory", AsyncMock())

    called = {"drain": False}

    async def fake_drain():
        called["drain"] = True

    monkeypatch.setattr(model_pool, "drain_background_persists", fake_drain)
    async with main_module.lifespan(main_module.app):
        pass
    assert called["drain"], "lifespan shutdown must flush fire-and-forget persists"
