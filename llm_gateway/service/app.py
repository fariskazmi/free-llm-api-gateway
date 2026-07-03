"""Request-tier service. Stateless; scale N. All admission via shared Redis."""

import hmac
import os
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request, Response

from llm_gateway.engine import inventory_readiness
from llm_gateway.engine.model_pool_facade import model_pool
from llm_gateway.service import metrics
from llm_gateway.service.admin_routes import router as admin_router
from llm_gateway.service.auth import require_gateway_token
from llm_gateway.service.handler import serve_generate
from llm_gateway.service.openai_compat import router as openai_compat_router
from llm_gateway.settings import gateway_settings
from llm_gateway.wire import GenerateRequest, WireError, WireGeneration


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    # Flush the pool's fire-and-forget provider-state/health/metric writes so a
    # rolling replica shutdown never drops in-flight durable state.
    await model_pool.drain_background_persists()


app = FastAPI(title="llm-gateway", lifespan=lifespan)

# AI / provider-inventory admin surface (auth is enforced router-wide by the
# same require_gateway_token shared secret as the generate endpoints).
app.include_router(admin_router, prefix="/admin")

# OpenAI-compatible reuse surface (POST /v1/chat/completions). Auth is per-route
# via the P2.1 ConsumerAuth bearer dependency, NOT the X-Gateway-Token secret.
app.include_router(openai_compat_router)


@app.get("/healthz")
async def healthz():
    return {"status": "ok"}


@app.get("/readyz")
async def readyz(response: Response):
    # NOTE: get_ai_inventory_bootstrap_status is async and the persisted payload
    # keys the readiness on "state" (not "status") — verified against
    # inventory_readiness before wiring.
    status = await inventory_readiness.get_ai_inventory_bootstrap_status()
    ready = (status or {}).get("state") == "ready"
    if not ready:
        response.status_code = 503
    return {"status": "ready" if ready else "warming", "detail": status}


@app.post(
    "/v1/generate",
    dependencies=[Depends(require_gateway_token)],
    response_model=WireGeneration | WireError,
)
async def generate(request: GenerateRequest, response: Response):
    # Status contract: warming -> 503 + WireError envelope; exhaustion/config
    # -> 502 + envelope. A transport-level 5xx without an envelope stays a
    # client-side GatewayUnavailableError (P1.9 pins the exact bytes).
    outcome = await serve_generate(request)
    if isinstance(outcome, WireError):
        response.status_code = 503 if outcome.error_type == "AIInventoryWarmingError" else 502
    return outcome


@app.post("/v1/can-generate", dependencies=[Depends(require_gateway_token)])
async def can_generate(payload: dict):
    return {
        "can_generate": await model_pool.can_generate(
            required_capabilities=set(payload.get("required_capabilities") or []) or None,
            preferred_capabilities=set(payload.get("preferred_capabilities") or []) or None,
            routing_profile=payload.get("routing_profile"),
        )
    }


def _metrics_request_authorized(request: Request) -> bool:
    """Gate GET /metrics behind METRICS_TOKEN -- mirrors src/main.py's
    convention exactly (see tests/api/test_metrics_gate.py): a bearer token
    (``Authorization: Bearer ...`` or ``X-Metrics-Token``) is required
    whenever METRICS_TOKEN is configured; access is open when it is unset (no
    ENVIRONMENT distinction, same as the host app's gate). Precedence: an
    explicit runtime env override, else the pydantic-settings value (covers
    METRICS_TOKEN set only in .env).
    """
    expected = (
        os.environ.get("METRICS_TOKEN", "").strip()
        or (gateway_settings.METRICS_TOKEN or "").strip()
    )
    if not expected:
        return True
    provided = request.headers.get("x-metrics-token")
    if not provided:
        authorization = request.headers.get("authorization", "")
        if authorization.lower().startswith("bearer "):
            provided = authorization[7:].strip()
    return bool(provided) and hmac.compare_digest(provided, expected)


@app.get("/metrics", include_in_schema=False)
async def metrics_endpoint(request: Request):
    if not _metrics_request_authorized(request):
        raise HTTPException(status_code=401, detail="metrics access requires a valid token")
    return Response(content=metrics.render_latest(), media_type=metrics.CONTENT_TYPE_LATEST)
