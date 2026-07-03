"""Facade integration for the distributed AdmissionController (P1 Task 6).

Every test drives a real generation through ModelPool with provider I/O stubbed
at the HTTP boundary (the golden-harness pattern), plus a real Redis for the
admission primitives. The flag ``AI_ADMISSION_MODE`` gates all three wiring
points: the dispatch guard (rate+lease), the failure write-through, and the
read-before-dispatch pre-filter. Default (``local``) mode must be untouched.

Golden fixtures (``engine_redis_mock``, ``golden_pool``, ``stub_httpx``) are
imported from the golden conftest so pytest registers them here; ``admission_redis``
comes from this package's own conftest and provides the real-Redis skip gate.
"""

import logging
from unittest.mock import MagicMock

import httpx
import pytest
import redis.asyncio as aioredis
from pydantic import BaseModel

from llm_gateway.admission.controller import AdmissionController
from llm_gateway.contract import AllModelsExhaustedError
from llm_gateway.settings import gateway_settings
from tests.golden.conftest import (  # noqa: F401 — re-exported as fixtures
    engine_redis_mock,
    golden_pool,
    load_transcript,
    stub_httpx,
)
from tests.golden.factories import install_single_candidate

pytestmark = pytest.mark.redis


class GoldenResult(BaseModel):
    category_slug: str
    confidence: float


@pytest.fixture
def shared_pool(golden_pool, admission_redis, monkeypatch):  # noqa: F811 — golden_pool is a fixture
    """golden_pool in shared mode with a real-Redis AdmissionController injected
    under an isolated per-test key prefix."""
    client, prefix = admission_redis
    monkeypatch.setattr(gateway_settings, "AI_ADMISSION_MODE", "shared")
    controller = AdmissionController(gateway_settings, client, key_prefix=prefix)
    golden_pool._admission_controller = controller
    return golden_pool, client, prefix, controller


async def _generate_groq(pool, contents="categorize: AGV K6 helmet", **kwargs):
    return await pool.generate_with_metadata(
        contents,
        response_schema=GoldenResult,
        structured_output_mode="json_schema",
        feature_name="golden",
        **kwargs,
    )


# ----------------------------------------------------------------------------- #
# 1. Dispatch guard: a 1-RPM lane rate-denies the second generate.
# ----------------------------------------------------------------------------- #
async def test_shared_mode_rate_limit_denies_second_generate(shared_pool, stub_httpx, monkeypatch):  # noqa: F811
    pool, _client, _prefix, _controller = shared_pool
    # Force groq to a 1-RPM ceiling (safety factor 1.0 so the floor stays 1).
    monkeypatch.setattr(gateway_settings, "AI_PROVIDER_RATE_LIMITS", "groq=1/1000")
    monkeypatch.setattr(gateway_settings, "AI_RATE_LIMIT_SAFETY_FACTOR", 1.0)
    install_single_candidate(pool, "groq")
    stub_httpx.update(provider="groq", mode="json_schema")

    first = await _generate_groq(pool)
    assert isinstance(first.result, GoldenResult)
    assert first.provider == "groq"

    # The 1-RPM groq token is spent: the only candidate is rate-denied at the
    # dispatch guard, the walk exhausts, and the sentinel survives intact.
    with pytest.raises(AllModelsExhaustedError) as exc:
        await _generate_groq(pool, "categorize: AGV K6 helmet again")
    assert "models exhausted" in str(exc.value)


# ----------------------------------------------------------------------------- #
# 2. Failure write-through: a 429 pins a cooldown key BEFORE generate returns.
# ----------------------------------------------------------------------------- #
async def test_shared_mode_429_writes_cooldown_before_generate_returns(shared_pool, monkeypatch):
    pool, client, prefix, _controller = shared_pool
    install_single_candidate(pool, "groq")

    def handler(request):
        return httpx.Response(
            429, json={"error": "rate limited"}, headers={"retry-after": "120"}
        )

    real = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda *a, **k: real(*a, **{**k, "transport": httpx.MockTransport(handler)}),
    )

    with pytest.raises(AllModelsExhaustedError):
        await _generate_groq(pool, max_retries_per_model=1)

    # Write-through pin: the awaited report_failure ran inside generate(), so the
    # cooldown key is already present the instant generate() returned.
    cool_keys = [k async for k in client.scan_iter(f"{prefix}:cool:*")]
    assert any("groq" in key for key in cool_keys), cool_keys


# ----------------------------------------------------------------------------- #
# 3. Read-before-dispatch: a precooled lane is dropped before any request.
# ----------------------------------------------------------------------------- #
async def test_shared_mode_precooled_lane_never_dispatches(shared_pool, stub_httpx):  # noqa: F811
    pool, _client, _prefix, controller = shared_pool
    install_single_candidate(pool, "groq")
    stub_httpx.update(provider="groq", mode="json_schema")
    # Precool the groq lane directly (quota cooldown -> blocked_lanes reports it).
    await controller._breaker.record_failure("groq", kind="quota_exhausted", cooldown_seconds=300)

    with pytest.raises(AllModelsExhaustedError):
        await _generate_groq(pool)

    # The pre-filter dropped groq before the walk, so the provider stub was never hit.
    assert stub_httpx["requests"] == []


# ----------------------------------------------------------------------------- #
# 4. Fail-closed: unreachable Redis engages the local clamp; generation works.
# ----------------------------------------------------------------------------- #
async def test_shared_mode_fails_closed_when_redis_unreachable(
    golden_pool, admission_redis, stub_httpx, monkeypatch, caplog  # noqa: F811
):
    # admission_redis is a dependency only for the REDIS_TEST_URL skip gate; this
    # test deliberately points the controller at a closed port instead.
    monkeypatch.setattr(gateway_settings, "AI_ADMISSION_MODE", "shared")
    bad_redis = aioredis.from_url("redis://127.0.0.1:6390/9")  # nothing listening
    controller = AdmissionController(gateway_settings, bad_redis)
    golden_pool._admission_controller = controller
    install_single_candidate(golden_pool, "groq")
    stub_httpx.update(provider="groq", mode="json_schema")

    with caplog.at_level(logging.WARNING):
        generation = await _generate_groq(golden_pool)

    assert isinstance(generation.result, GoldenResult)  # still generates via fallback
    assert controller._fallback_active is True
    assert any(
        "admission_redis_down_fail_closed" in record.getMessage() for record in caplog.records
    )
    await bad_redis.aclose()


async def test_shared_mode_fallback_clamps_concurrency_to_one(
    golden_pool, admission_redis, monkeypatch  # noqa: F811
):
    """Peak-in-flight assertion: ``LocalFallbackController.admit()`` is
    non-blocking — a per-lane ``asyncio.Semaphore(1)`` DENIES immediately when
    locked rather than waiting for the permit (controller.py: ``if
    sem.locked(): return Admission(False, ...)``, acquired without ever
    awaiting the semaphore itself). With a single installed candidate, a denial
    breaks the walk straight to ``AllModelsExhaustedError`` (the admission-guard
    in model_pool_facade.py: denial -> break -> no remaining candidates). So two
    concurrent generates against one lane must resolve as exactly one success +
    one ``AllModelsExhaustedError`` — never two successes — and their provider
    I/O must NEVER be in flight at the same time.

    A gated async httpx handler holds the winning request's dispatch open (well
    past the point its semaphore permit is acquired) long enough for the loser
    to reach its own admit() call and observe the lane locked. This proves real
    contention: the previous assertion ("successes", i.e. >=1) merely observed
    that the winner's entire mocked cycle (~5-6ms, traced empirically in Fix
    round 1) reliably completed and freed the semaphore before the loser's own
    independent redis-connect-refused round trip even resolved, so both calls
    happened to succeed 100% of the time and the clamp was never exercised.
    """
    import asyncio

    monkeypatch.setattr(gateway_settings, "AI_ADMISSION_MODE", "shared")
    bad_redis = aioredis.from_url("redis://127.0.0.1:6390/9")
    controller = AdmissionController(gateway_settings, bad_redis)
    golden_pool._admission_controller = controller
    install_single_candidate(golden_pool, "groq")

    in_flight = {"now": 0, "peak": 0}
    release_gate = asyncio.Event()
    canned = load_transcript("groq", "json_schema")

    # stub_httpx's own handler is sync-only, so build a dedicated MockTransport
    # here with an async handler (httpx.MockTransport supports either — see
    # httpx._transports.mock.MockTransport.handle_async_request) to hold the
    # winning dispatch open on release_gate.
    async def slow_handler(request: httpx.Request) -> httpx.Response:
        in_flight["now"] += 1
        in_flight["peak"] = max(in_flight["peak"], in_flight["now"])
        await release_gate.wait()
        in_flight["now"] -= 1
        return httpx.Response(canned["status"], json=canned["body"])

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda *a, **k: real_client(*a, **{**k, "transport": httpx.MockTransport(slow_handler)}),
    )

    task1 = asyncio.create_task(_generate_groq(golden_pool))
    task2 = asyncio.create_task(_generate_groq(golden_pool))
    await asyncio.sleep(0.2)  # let the loser's admit() resolve against the held lane
    release_gate.set()
    results = await asyncio.gather(task1, task2, return_exceptions=True)

    successes = [r for r in results if not isinstance(r, BaseException)]
    failures = [r for r in results if isinstance(r, BaseException)]
    # DENY semantics, not WAIT: exactly one task gets the lane's lone permit; the
    # other is refused outright rather than succeeding late.
    assert len(successes) == 1, results
    assert len(failures) == 1, results
    assert isinstance(failures[0], AllModelsExhaustedError), failures
    assert isinstance(successes[0].result, GoldenResult)
    assert in_flight["peak"] == 1, in_flight  # the clamp serialized provider I/O
    assert controller._fallback_active is True
    await bad_redis.aclose()


# ----------------------------------------------------------------------------- #
# 5. Local mode (default): the flag gates everything — zero Redis keys written.
# ----------------------------------------------------------------------------- #
async def test_local_mode_writes_no_admission_keys(golden_pool, admission_redis, stub_httpx):  # noqa: F811
    client, prefix = admission_redis
    # NOTE: AI_ADMISSION_MODE stays at "local" via the tests/conftest.py pin
    # (the settings default is now "shared"); no monkeypatch here.
    install_single_candidate(golden_pool, "groq")
    stub_httpx.update(provider="groq", mode="json_schema")

    generation = await _generate_groq(golden_pool)
    assert isinstance(generation.result, GoldenResult)

    # The controller was never even constructed, and nothing touched Redis.
    assert golden_pool._admission_controller is None
    keys = [k async for k in client.scan_iter(f"{prefix}*")]
    assert keys == []


# ----------------------------------------------------------------------------- #
# 6. Lazy property wiring: an uninjected pool builds its own AdmissionController
#    from the host Redis binding (production path), and caches it.
# ----------------------------------------------------------------------------- #
async def test_admission_property_constructs_controller_from_host_redis(
    golden_pool, monkeypatch  # noqa: F811
):
    monkeypatch.setattr(gateway_settings, "AI_ADMISSION_MODE", "shared")
    assert golden_pool._admission_controller is None  # nothing injected

    from llm_gateway import _host

    # register_script() is synchronous on a real redis-py client; engine_redis_mock's
    # AsyncMock would make it async by default, leaving an unawaited-coroutine
    # RuntimeWarning at GC time (mirrors that fixture's own .pipeline() handling).
    monkeypatch.setattr(_host.redis_client, "register_script", MagicMock())

    controller = golden_pool._admission

    assert isinstance(controller, AdmissionController)
    assert controller is golden_pool._admission  # cached, not rebuilt on 2nd access
    # Wired to the canonical host Redis binding (attribute name per controller.py).
    assert controller._redis is _host.redis_client
