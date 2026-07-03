"""Infrastructure layer for the standalone gateway.

Reimplements the host bindings the engine reaches through ``_host.py`` —
SQLAlchemy Base/models, the async DB engine + worker session factories,
structlog logging, the Redis client proxy, durable runtime-state helpers, and
the Prometheus pool gauge — all repointed at ``llm_gateway.settings``. This is
the standalone analog of what the motorcyclegearpicker backend provided in P0.
"""
