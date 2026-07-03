"""Typed admin SDK for the llm-gateway service.

Thin ``httpx`` wrappers, one method per ``/admin`` route, returning the parsed
JSON body. The fault taxonomy mirrors ``transports.py`` (P1.9):

* transport faults, auth rejection (401), and any response WITHOUT a parseable
  JSON body raise ``GatewayUnavailableError``;
* a non-2xx response that DOES carry a JSON body is re-raised as an
  ``HTTPException`` with the same status + detail, so the app-side proxy stays
  transparent to the admin UI (a service-side 400 surfaces as a 400, not a 200).

Pass a pre-built ``client`` (e.g. one over ``httpx.ASGITransport``) to test
without a network; that client owns its own ``X-Gateway-Token`` header. When
``client`` is None a real ``httpx.AsyncClient`` is built with the shared secret.
"""

from __future__ import annotations

from typing import Any

import httpx
from fastapi import HTTPException

from llm_gateway.contract import GatewayUnavailableError

_ADMIN_PREFIX = "/admin"


class GatewayAdminClient:
    def __init__(
        self,
        base_url: str,
        token: str,
        client: httpx.AsyncClient | None = None,
    ):
        self._client = client or httpx.AsyncClient(
            base_url=base_url,
            headers={"X-Gateway-Token": token},
            timeout=httpx.Timeout(connect=5.0, read=30.0, write=30.0, pool=5.0),
        )

    async def _request(self, method: str, path: str, *, json: Any | None = None) -> Any:
        try:
            resp = await self._client.request(method, f"{_ADMIN_PREFIX}{path}", json=json)
        except httpx.HTTPError as exc:
            raise GatewayUnavailableError(f"llm-gateway admin unreachable: {exc}") from exc
        if resp.status_code == 401:
            raise GatewayUnavailableError("gateway admin auth rejected")
        try:
            payload = resp.json()
        except ValueError as exc:
            raise GatewayUnavailableError(
                f"llm-gateway admin returned a non-JSON body (status {resp.status_code})"
            ) from exc
        if 200 <= resp.status_code < 300:
            return payload
        # Non-2xx WITH a JSON body: preserve the exact status + detail so the app
        # proxy stays transparent (a validation 400 stays a 400).
        # Coupling: the gateway service intentionally uses FastAPI default handlers
        # ({"detail": ...}); registering the app's envelope handlers on the service
        # would double-wrap admin errors through this unwrap.
        detail = payload.get("detail", payload) if isinstance(payload, dict) else payload
        raise HTTPException(status_code=resp.status_code, detail=detail)

    # ── Read routes ──────────────────────────────────────────────────────────
    async def get_ai_health(self) -> Any:
        return await self._request("GET", "/ai-health")

    async def get_ai_runtime_metrics(self) -> Any:
        return await self._request("GET", "/ai-runtime-metrics")

    async def get_ai_provider_inventory(self) -> Any:
        return await self._request("GET", "/ai-provider-inventory")

    # ── Long-running dispatches ──────────────────────────────────────────────
    async def refresh_ai_provider_inventory(self) -> Any:
        return await self._request("POST", "/ai-provider-inventory/refresh")

    async def probe_all_ai_providers(self) -> Any:
        return await self._request("POST", "/ai-provider-inventory/probe-all")

    async def get_probe_all_ai_providers_status(self, task_id: str) -> Any:
        return await self._request("GET", f"/ai-provider-inventory/probe-all/{task_id}")

    async def certify_ai_provider_inventory(self, payload: dict[str, Any]) -> Any:
        return await self._request("POST", "/ai-provider-inventory/certify", json=payload)

    # ── Routing / probe ──────────────────────────────────────────────────────
    async def preview_ai_provider_routing(self, payload: dict[str, Any]) -> Any:
        return await self._request(
            "POST", "/ai-provider-inventory/routing-preview", json=payload
        )

    async def probe_ai_provider(self, provider: str, payload: dict[str, Any] | None = None) -> Any:
        return await self._request(
            "POST", f"/ai-provider-inventory/{provider}/probe", json=payload or {}
        )

    # ── Manual state mutation ────────────────────────────────────────────────
    async def disable_ai_provider(self, payload: dict[str, Any]) -> Any:
        return await self._request("POST", "/ai-provider-inventory/disable", json=payload)

    async def enable_ai_provider(self, payload: dict[str, Any]) -> Any:
        return await self._request("POST", "/ai-provider-inventory/enable", json=payload)

    async def clear_ai_provider_circuit_breaker(self, payload: dict[str, Any]) -> Any:
        return await self._request(
            "POST", "/ai-provider-inventory/circuit-breaker/clear", json=payload
        )

    async def clear_ai_provider_capability_mismatch(self, payload: dict[str, Any]) -> Any:
        return await self._request(
            "POST", "/ai-provider-inventory/capability-mismatch/clear", json=payload
        )

    # ── Quarantine ───────────────────────────────────────────────────────────
    async def quarantine_ai_provider_model(self, payload: dict[str, Any]) -> Any:
        return await self._request("POST", "/ai-provider-inventory/quarantine", json=payload)

    async def clear_ai_provider_model_quarantine(self, payload: dict[str, Any]) -> Any:
        return await self._request("DELETE", "/ai-provider-inventory/quarantine", json=payload)

    async def clear_ai_provider_model_quarantine_post(self, payload: dict[str, Any]) -> Any:
        return await self._request(
            "POST", "/ai-provider-inventory/quarantine/clear", json=payload
        )

    # ── Alerts ───────────────────────────────────────────────────────────────
    async def get_ai_alerts(self) -> Any:
        return await self._request("GET", "/ai-alerts")

    async def acknowledge_ai_alert(self, payload: dict[str, Any]) -> Any:
        return await self._request("POST", "/ai-alerts/acknowledge", json=payload)

    async def acknowledge_ai_alert_legacy(self, alert_id: str) -> Any:
        return await self._request("POST", f"/ai-alerts/{alert_id}/acknowledge")

    async def aclose(self) -> None:
        await self._client.aclose()
