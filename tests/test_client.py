import inspect

import pytest

from llm_gateway import contract
from llm_gateway.client import InProcessTransport, LLMGatewayClient


class _StubPool:
    """Records calls; returns canned ModelGeneration / raises canned errors."""

    def __init__(self, generation=None, error=None, can=True):
        self.generation, self.error, self.can = generation, error, can
        self.calls: list[tuple[str, dict]] = []

    async def generate_with_metadata(self, **kwargs):
        self.calls.append(("generate_with_metadata", kwargs))
        if self.error:
            raise self.error
        return self.generation

    async def can_generate(self, **kwargs):
        self.calls.append(("can_generate", kwargs))
        return self.can

    async def warmup_models(self):
        return {"groq": True}

    async def drain_background_persists(self):
        self.calls.append(("drain", {}))


def _gen(result):
    return contract.ModelGeneration(
        result=result, provider="groq", model="m", attempt=1, prompt_hash="x",
        schema_name=None, feature_name=None, duration_ms=1.0,
    )


async def test_generate_returns_result_and_forwards_every_param():
    pool = _StubPool(generation=_gen("hello"))
    client = LLMGatewayClient(transport=InProcessTransport(pool=pool))
    out = await client.generate(
        "prompt", response_schema=None, max_retries_per_model=2, feature_name="f",
        routing_profile="p", required_capabilities={"text"}, preferred_capabilities=set(),
        max_output_tokens=64, timeout_seconds=5.0, structured_output_mode="json_prompt",
        system_instruction="sys",
    )
    assert out == "hello"
    _, kwargs = pool.calls[0]
    assert kwargs["contents"] == "prompt"
    assert kwargs["system_instruction"] == "sys"
    assert kwargs["max_retries_per_model"] == 2


async def test_exceptions_pass_through_unwrapped():
    pool = _StubPool(error=contract.AllModelsExhaustedError(contract.PROVIDER_EXHAUSTION_MESSAGE))
    client = LLMGatewayClient(transport=InProcessTransport(pool=pool))
    with pytest.raises(contract.AllModelsExhaustedError) as exc_info:
        await client.generate("prompt")
    assert contract.PROVIDER_EXHAUSTION_MESSAGE in str(exc_info.value)
    assert type(exc_info.value) is contract.AllModelsExhaustedError


async def test_client_signatures_match_pool_verbatim():
    from llm_gateway.engine.model_pool_facade import ModelPool

    for name in ("generate", "generate_with_metadata", "can_generate"):
        pool_params = inspect.signature(getattr(ModelPool, name)).parameters
        client_params = inspect.signature(getattr(LLMGatewayClient, name)).parameters
        assert list(pool_params) == list(client_params), name
        for p in pool_params.values():
            assert client_params[p.name].default == p.default, f"{name}.{p.name}"
            assert client_params[p.name].kind == p.kind, f"{name}.{p.name}"
