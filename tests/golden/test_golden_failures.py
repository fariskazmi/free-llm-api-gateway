"""Golden failure-path contracts.

These pin the four exception outcomes every consumer depends on (the sentinel
strings are matched with ``in str(exc)`` across the codebase and the hierarchy
drives Celery defer-vs-retry-vs-fail): missing keys, empty candidates, warming
inventory (defer subclass), and every candidate failing.
"""

import httpx
import pytest

from llm_gateway import contract
from llm_gateway.client import InProcessTransport, LLMGatewayClient, LoopbackTransport
from llm_gateway.engine import model_pool_facade as facade
from tests.golden.factories import install_single_candidate


# ``test_no_keys`` builds its OWN cleared-key pool (golden_pool sets fake keys), so
# it cannot use the ``golden_client`` fixture; parametrize the transport directly
# so it still runs across all three fidelity legs (in-process, wire, real HTTP).
@pytest.mark.parametrize("transport_kind", ["inprocess", "loopback", "http-asgi"])
async def test_no_keys_raises_configuration_error(monkeypatch, engine_redis_mock, transport_kind):
    from llm_gateway.settings import gateway_settings
    from tests.golden.conftest import FAKE_KEYS, _build_http_asgi_client

    # FAKE_KEYS plus the two fallback fields the primaries defer to
    # (vercel_ai_gateway -> AI_GATEWAY_API_KEY, kilocode -> KILO_API_KEY); the dev
    # container sets a real AI_GATEWAY_API_KEY, so clearing only the primaries would
    # leave vercel configured and skip the no-keys guard.
    for field in (*FAKE_KEYS, "AI_GATEWAY_API_KEY", "KILO_API_KEY"):
        monkeypatch.setattr(gateway_settings, field, "")
    pool = facade.ModelPool()

    http_client = None
    if transport_kind == "inprocess":
        transport = InProcessTransport(pool=pool)
    elif transport_kind == "loopback":
        transport = LoopbackTransport(pool=pool)
    else:  # http-asgi: AIConfigurationError must map through real HTTP too.
        transport, http_client = _build_http_asgi_client(pool, monkeypatch)
    client = LLMGatewayClient(transport=transport)

    try:
        with pytest.raises(contract.AIConfigurationError) as e:
            await client.generate("x")
        assert str(e.value) == contract.NO_PROVIDER_KEYS_MESSAGE
    finally:
        if http_client is not None:
            await http_client.aclose()


async def test_empty_candidates_raises_exhausted_with_sentinel(golden_pool, golden_client, monkeypatch):
    async def _not_warming():
        return False

    monkeypatch.setattr(golden_pool, "_provider_inventory_is_warming", _not_warming)

    with pytest.raises(contract.AllModelsExhaustedError) as e:
        await golden_client.generate("x")  # no records installed -> no candidates
    assert str(e.value) == contract.PROVIDER_EXHAUSTION_MESSAGE
    # Plain exhaustion, NOT the warming defer subclass.
    assert not isinstance(e.value, contract.AIInventoryWarmingError)


async def test_warming_inventory_raises_warming_subclass(golden_pool, golden_client, monkeypatch):
    async def _warming():
        return True

    monkeypatch.setattr(golden_pool, "_provider_inventory_is_warming", _warming)

    with pytest.raises(contract.AIInventoryWarmingError) as e:
        await golden_client.generate("x")
    assert str(e.value) == contract.INVENTORY_WARMING_MESSAGE
    # Defer semantics: callers catching AllModelsExhaustedError still catch this.
    assert isinstance(e.value, contract.AllModelsExhaustedError)


async def test_all_candidates_failing_raises_exhausted(golden_pool, golden_client, stub_httpx, monkeypatch):
    install_single_candidate(golden_pool, "groq")

    def handler(request):
        return httpx.Response(500, json={"error": "boom"})

    real = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda *a, **k: real(*a, **{**k, "transport": httpx.MockTransport(handler)}),
    )

    with pytest.raises(contract.AllModelsExhaustedError) as e:
        await golden_client.generate("x", max_retries_per_model=1)
    assert "models exhausted" in str(e.value)
