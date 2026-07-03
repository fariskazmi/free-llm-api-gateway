"""First-class Python SDK for the llm-gateway."""

from __future__ import annotations

from llm_gateway.contract import ModelGeneration
from llm_gateway.client.transports import GatewayTransport, InProcessTransport


class LLMGatewayClient:
    def __init__(self, transport: GatewayTransport | None = None):
        self._transport = transport or InProcessTransport()

    async def generate(
        self,
        contents: str,
        response_schema: type | None = None,
        max_retries_per_model: int = 1,
        feature_name: str | None = None,
        routing_profile: str | None = None,
        required_capabilities: set[str] | None = None,
        preferred_capabilities: set[str] | None = None,
        max_output_tokens: int | None = None,
        timeout_seconds: float | None = None,
        structured_output_mode: str | None = None,
        system_instruction: str | None = None,
    ) -> object:
        generation = await self.generate_with_metadata(
            contents=contents,
            response_schema=response_schema,
            max_retries_per_model=max_retries_per_model,
            feature_name=feature_name,
            routing_profile=routing_profile,
            required_capabilities=required_capabilities,
            preferred_capabilities=preferred_capabilities,
            max_output_tokens=max_output_tokens,
            timeout_seconds=timeout_seconds,
            structured_output_mode=structured_output_mode,
            system_instruction=system_instruction,
        )
        return generation.result

    async def generate_with_metadata(
        self,
        contents: str,
        response_schema: type | None = None,
        max_retries_per_model: int = 1,
        feature_name: str | None = None,
        routing_profile: str | None = None,
        required_capabilities: set[str] | None = None,
        preferred_capabilities: set[str] | None = None,
        max_output_tokens: int | None = None,
        timeout_seconds: float | None = None,
        structured_output_mode: str | None = None,
        system_instruction: str | None = None,
    ) -> ModelGeneration:
        return await self._transport.generate_with_metadata(
            contents=contents,
            response_schema=response_schema,
            max_retries_per_model=max_retries_per_model,
            feature_name=feature_name,
            routing_profile=routing_profile,
            required_capabilities=required_capabilities,
            preferred_capabilities=preferred_capabilities,
            max_output_tokens=max_output_tokens,
            timeout_seconds=timeout_seconds,
            structured_output_mode=structured_output_mode,
            system_instruction=system_instruction,
        )

    async def can_generate(
        self,
        *,
        required_capabilities: set[str] | None = None,
        preferred_capabilities: set[str] | None = None,
        routing_profile: str | None = None,
    ) -> bool:
        return await self._transport.can_generate(
            required_capabilities=required_capabilities,
            preferred_capabilities=preferred_capabilities,
            routing_profile=routing_profile,
        )

    async def warmup_models(self) -> dict[str, bool]:
        return await self._transport.warmup_models()

    async def drain_background_persists(self) -> None:
        await self._transport.drain_background_persists()
