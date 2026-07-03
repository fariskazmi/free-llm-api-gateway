"""Shared test configuration for the standalone gateway suite.

Ported from motorcyclegearpicker's ``backend/tests/conftest.py`` — trimmed to
only what the gateway tests actually rely on. The mgp root conftest also
defined app-domain SQLite models (DbUser/DbProduct/...), auth-token helpers,
and a ``mock_redis`` fixture patching ``src.core.redis.redis_client``; none of
that is used by any file under ``tests/`` here (the gateway binds Redis
exclusively through ``llm_gateway._host``, see tests/golden/conftest.py's own
``engine_redis_mock`` fixture), so it was intentionally left behind rather than
carried over.
"""

import os

# DURABLE_STATE_ENABLED gates all durable DB writes off for the suite (the
# golden/admission/service tests never touch a real Postgres unless a test
# explicitly opts into the `postgres`-marked lane).
os.environ.setdefault("DURABLE_STATE_ENABLED", "false")
# GatewaySettings defaults AI_ADMISSION_MODE to "shared"; pin "local" so
# admission never constructs a distributed AdmissionController over a mocked
# Redis (golden + unit tests stay hermetic). Tests that exercise shared
# admission set it explicitly via monkeypatch and inject a real Redis (see
# tests/admission/conftest.py + tests/service/conftest.py's REDIS_TEST_URL-
# gated `admission_redis`/`control_redis` fixtures, the `redis` marker lane).
os.environ.setdefault("AI_ADMISSION_MODE", "local")
