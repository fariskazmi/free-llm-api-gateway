"""Transports: how the SDK reaches an engine. P0 ships in-process; P1 adds HTTP."""

from __future__ import annotations

from typing import Protocol

import httpx

from llm_gateway.contract import ModelGeneration


class GatewayTransport(Protocol):
    async def generate_with_metadata(
        self, *, response_schema: type | None, **kwargs
    ) -> ModelGeneration: ...

    async def can_generate(self, **kwargs) -> bool: ...

    async def warmup_models(self) -> dict[str, bool]: ...

    async def drain_background_persists(self) -> None: ...


class InProcessTransport:
    """Full-fidelity transport: hands the live Pydantic class to the engine."""

    def __init__(self, pool=None):
        self._pool = pool

    @property
    def pool(self):
        if self._pool is None:
            from llm_gateway.engine.model_pool_facade import model_pool
            self._pool = model_pool
        return self._pool

    async def generate_with_metadata(self, *, response_schema, **kwargs) -> ModelGeneration:
        return await self.pool.generate_with_metadata(
            response_schema=response_schema, **kwargs
        )

    async def can_generate(self, **kwargs) -> bool:
        return await self.pool.can_generate(**kwargs)

    async def warmup_models(self) -> dict[str, bool]:
        return await self.pool.warmup_models()

    async def drain_background_persists(self) -> None:
        await self.pool.drain_background_persists()


class LoopbackTransport:
    """Serializes through the wire models and calls serve_generate in-process.
    Proves the P1 HTTP contract with no network. Client-side re-hydration
    happens HERE — identically to the future HTTPTransport."""

    def __init__(self, pool=None):
        self._pool = pool

    async def generate_with_metadata(self, *, response_schema, **kwargs) -> ModelGeneration:
        from llm_gateway.service.handler import serve_generate
        from llm_gateway.wire import GenerateRequest

        request = GenerateRequest.for_schema(response_schema=response_schema, **kwargs)
        # Round-trip through JSON exactly as HTTP will.
        request = GenerateRequest.model_validate_json(request.model_dump_json())
        outcome = await serve_generate(request, pool=self._pool)
        outcome = type(outcome).model_validate_json(outcome.model_dump_json())
        return rehydrate(outcome, response_schema)

    async def can_generate(self, **kwargs) -> bool:
        pool = self._pool
        if pool is None:
            from llm_gateway.engine.model_pool_facade import model_pool
            pool = model_pool
        return await pool.can_generate(**kwargs)

    async def warmup_models(self) -> dict[str, bool]:
        pool = self._pool
        if pool is None:
            from llm_gateway.engine.model_pool_facade import model_pool
            pool = model_pool
        return await pool.warmup_models()

    async def drain_background_persists(self) -> None:
        if self._pool is not None:
            await self._pool.drain_background_persists()


class HTTPTransport:
    """Reaches a remote llm-gateway over HTTP and enforces the P1.9 fault
    taxonomy — the ONLY place HTTP outcomes become contract exceptions.

    Envelope FIRST, status code SECOND: a ``WireError`` body is mapped to its
    contract exception regardless of the HTTP status (the service pairs 502 with
    exhaustion/config and 503 with warming, both carrying an envelope). Only
    responses *without* a parseable envelope fall back to
    ``GatewayUnavailableError`` keyed on the status code. Client-side
    re-hydration happens via the shared ``rehydrate`` — identical to
    ``LoopbackTransport`` — so the wire contract is transport-independent.

    Pass a pre-built ``client`` (e.g. one over ``httpx.ASGITransport`` or
    ``httpx.MockTransport``) to test without a network; that client owns its own
    ``X-Gateway-Token`` header. When ``client`` is None a real
    ``httpx.AsyncClient`` is constructed with the shared-secret header and a
    split timeout (connect=5, read=timeout_seconds, write=30, pool=5).
    """

    def __init__(
        self,
        base_url: str,
        token: str,
        timeout_seconds: float = 120.0,
        client: httpx.AsyncClient | None = None,
    ):
        self._client = client or httpx.AsyncClient(
            base_url=base_url,
            headers={"X-Gateway-Token": token},
            timeout=httpx.Timeout(connect=5.0, read=timeout_seconds, write=30.0, pool=5.0),
        )

    async def generate_with_metadata(self, *, response_schema, **kwargs) -> ModelGeneration:
        from llm_gateway import contract
        from llm_gateway.wire import GenerateRequest, WireError, WireGeneration

        request = GenerateRequest.for_schema(response_schema=response_schema, **kwargs)
        post_kwargs: dict = {
            "content": request.model_dump_json(),
            "headers": {"content-type": "application/json"},
        }
        # Per-call timeout override: ``timeout_seconds`` is the server's own
        # per-provider budget (it travels in the request body). Give the client
        # read timeout that budget PLUS a 30s grace so the server can hit its
        # budget and answer with its own envelope before the client abandons the
        # socket; a client that gave up first would surface a spurious
        # GatewayTimeoutError instead of the real outcome.
        if request.timeout_seconds is not None:
            post_kwargs["timeout"] = httpx.Timeout(
                connect=5.0, read=request.timeout_seconds + 30.0, write=30.0, pool=5.0
            )

        try:
            resp = await self._client.post("/v1/generate", **post_kwargs)
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise contract.GatewayUnavailableError(f"llm-gateway unreachable: {exc}") from exc
        except httpx.ReadTimeout as exc:
            # Generation is not idempotent (it spends provider quota): NO
            # auto-retry — surface the timeout for the caller's generic retry.
            raise contract.GatewayTimeoutError(f"llm-gateway timed out: {exc}") from exc

        if resp.status_code == 401:
            raise contract.GatewayUnavailableError("gateway auth rejected")
        try:
            payload = resp.json()
        except ValueError as exc:
            raise contract.GatewayUnavailableError(
                f"llm-gateway returned a non-JSON body (status {resp.status_code})"
            ) from exc
        if not isinstance(payload, dict):
            raise contract.GatewayUnavailableError(
                f"llm-gateway returned a non-envelope body (status {resp.status_code})"
            )
        if payload.get("status") == "error":
            return rehydrate(WireError.model_validate(payload), response_schema)  # always raises
        if resp.status_code != 200:
            raise contract.GatewayUnavailableError(
                f"llm-gateway returned status {resp.status_code} without an error envelope"
            )
        return rehydrate(WireGeneration.model_validate(payload), response_schema)

    async def can_generate(self, **kwargs) -> bool:
        # Fail-closed feature gate: callers treat this as a capability probe, so
        # ANY transport fault / non-200 / unparseable body resolves to False
        # rather than raising. Sets are JSON-encoded as sorted lists; the service
        # route (service.app) accepts a plain JSON object.
        payload = {
            "required_capabilities": sorted(kwargs.get("required_capabilities") or []) or None,
            "preferred_capabilities": sorted(kwargs.get("preferred_capabilities") or []) or None,
            "routing_profile": kwargs.get("routing_profile"),
        }
        try:
            resp = await self._client.post("/v1/can-generate", json=payload)
        except httpx.HTTPError:
            return False
        if resp.status_code != 200:
            return False
        try:
            data = resp.json()
        except ValueError:
            return False
        return bool(isinstance(data, dict) and data.get("can_generate", False))

    async def warmup_models(self) -> dict[str, bool]:
        """No-op over HTTP: the service warms its own inventory via the control
        plane (P1.8 exposes no ``/v1/warmup`` endpoint). Returns ``{}`` so callers
        that iterate the result get an empty mapping rather than an error."""
        return {}

    async def drain_background_persists(self) -> None:
        """No-op over HTTP: the service flushes its own fire-and-forget provider
        persists on its own shutdown (see ``service.app`` lifespan)."""
        return None


def rehydrate(outcome, response_schema: type | None) -> ModelGeneration:
    """Wire envelope -> contract objects. The ONLY place wire errors become
    exceptions; keep the mapping exhaustive.

    Accepted boundary (report §6): the server shim validates required-key
    PRESENCE only, so a payload that clears the server can still fail this
    final client-side ``model_validate`` on a custom ``@field_validator``.
    That raises ``pydantic.ValidationError`` straight to the caller with NO
    re-route — the fidelity gap versus the in-process path is confined to
    validator-only failures on post-salvage payloads. It is surfaced, never
    silently swallowed.
    """
    from llm_gateway import contract as c
    from llm_gateway.wire import WireError

    if isinstance(outcome, WireError):
        exc_class = {
            "AllModelsExhaustedError": c.AllModelsExhaustedError,
            "AIInventoryWarmingError": c.AIInventoryWarmingError,
            "AIConfigurationError": c.AIConfigurationError,
        }.get(outcome.error_type)
        if exc_class is None:
            from llm_gateway.engine.response_parsing import OutputValidationError
            raise OutputValidationError(outcome.message)
        raise exc_class(outcome.message)

    if response_schema is not None and outcome.parsed is not None:
        result: object = response_schema.model_validate(outcome.parsed)
    else:
        result = outcome.text
    return c.ModelGeneration(
        result=result, provider=outcome.provider, model=outcome.model,
        attempt=outcome.attempt, prompt_hash=outcome.prompt_hash,
        schema_name=outcome.schema_name, feature_name=outcome.feature_name,
        duration_ms=outcome.duration_ms, routing_profile=outcome.routing_profile,
        structured_output_mode=outcome.structured_output_mode,
        fallback_rank=outcome.fallback_rank, credential_id=outcome.credential_id,
        credential_label=outcome.credential_label,
    )
