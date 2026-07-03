"""Request-tier auth: a shared-secret ``X-Gateway-Token`` header (P1).

Constant-time compared against ``LLM_GATEWAY_AUTH_TOKEN``. The token is only
optional in development; a non-development deploy with no token configured, or
with the token still set to a shipped placeholder (e.g. .env.production.example's
"replace-with-a-strong-random-gateway-token", which is non-empty but publicly
known), is a misconfiguration and fails closed with 500 rather than silently
accepting unauthenticated -- or publicly-known-secret -- traffic.
"""

from __future__ import annotations

import secrets

from fastapi import Header, HTTPException

from llm_gateway.settings import gateway_settings, is_placeholder_secret

GATEWAY_TOKEN_HEADER = "X-Gateway-Token"


def require_gateway_token(
    x_gateway_token: str | None = Header(default=None, alias=GATEWAY_TOKEN_HEADER),
) -> None:
    """FastAPI dependency enforcing the shared-secret gateway token."""
    expected = gateway_settings.LLM_GATEWAY_AUTH_TOKEN
    if not expected or is_placeholder_secret(expected):
        # No token configured, or still a shipped placeholder: allowed only in
        # development (local convenience).
        if gateway_settings.ENVIRONMENT != "development":
            detail = (
                "LLM_GATEWAY_AUTH_TOKEN is not configured"
                if not expected
                else "LLM_GATEWAY_AUTH_TOKEN is set to a placeholder value"
            )
            raise HTTPException(status_code=500, detail=detail)
        return
    # Compare bytes, not str: ASGI decodes header values as latin-1, so a raw
    # non-ASCII byte in the token header survives as a non-ASCII `str`.
    # secrets.compare_digest(str, str) requires ASCII-only strings and raises
    # TypeError otherwise -- uncaught, that turns one bad byte into an
    # attacker-triggerable 500 instead of a 401. bytes objects have no such
    # restriction and compare_digest stays constant-time either way.
    provided = (x_gateway_token or "").encode("utf-8", "surrogateescape")
    if not secrets.compare_digest(provided, expected.encode("utf-8")):
        raise HTTPException(status_code=401, detail="invalid gateway token")
