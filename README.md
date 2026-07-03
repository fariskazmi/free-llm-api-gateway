# free-llm-api-gateway

A self-hosted multi-provider free-tier LLM gateway with an **OpenAI-compatible API**.
Consume it with any OpenAI client (Python, Node, …) by pointing `base_url` at the
gateway and using a minted consumer key. Nothing about the client is
gateway-specific: it is a stock `openai` client with a different `base_url`.

The gateway fans a single request out across many free-tier providers, ranks
candidates by measured quality, enforces per-provider and per-consumer admission
limits, and salvages structured output — all behind the standard chat-completions
surface.

## Quickstart

Bring the gateway up, mint a consumer key against the admin endpoint, then call
it like any OpenAI endpoint.

### Reaching the gateway

Under this repo's `docker-compose.yml` the gateway listens on the `gateway`
service, port **8100** internally, and is published to the host at **8200**
(`http://localhost:8200`) by both the base stack and the dev overlay. Another
container on the *same* compose network reaches it at `http://gateway:8100`; a
consumer running in its own, separate compose project (e.g. a consuming app)
reaches it either via the published host port or by joining a shared
*external* docker network and using the `gateway` service name — see
`.env.example` for the full note.

### Mint a consumer key

Every consumer needs its own key, minted with the admin token
(`LLM_GATEWAY_AUTH_TOKEN`). The plaintext key is returned exactly once:

```bash
curl -sS -X POST http://localhost:8200/admin/consumers \
  -H "X-Gateway-Token: $LLM_GATEWAY_AUTH_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"name": "my-app"}'
# {"id": "...", "name": "my-app", "key": "lgw_..."}
```

Use the returned `key` as that consumer's `LLM_GATEWAY_CONSUMER_KEY` — it is
what gets passed as the openai client's `api_key` below.

### curl

```bash
curl https://your-gateway.example.com/v1/chat/completions \
  -H "Authorization: Bearer $LLM_GATEWAY_CONSUMER_KEY" \
  -H "Content-Type: application/json" \
  -d '{
        "model": "auto",
        "messages": [
          {"role": "user", "content": "Say hello in one sentence."}
        ]
      }'
```

### openai-python

```python
from openai import OpenAI

client = OpenAI(
    base_url="https://your-gateway.example.com/v1",
    api_key="<your-minted-consumer-key>",
)

resp = client.chat.completions.create(
    model="auto",  # or a routing-profile name, e.g. "narrative_quality"
    messages=[{"role": "user", "content": "Say hello in one sentence."}],
)
print(resp.choices[0].message.content)

# Provider/model attribution + routing/latency ride back on response headers:
#   X-LLM-Gateway-Provider, X-LLM-Gateway-Model,
#   X-LLM-Gateway-Fallback-Rank, X-LLM-Gateway-Duration-Ms
```

Streaming, `response_format={"type": "json_schema", ...}`, and `model: "auto"`
all work exactly as they do against api.openai.com.

## Design

The gateway is **OpenAI-first**: `/v1/chat/completions` is the primary — and
sufficient — interface. Every differentiated feature rides *over* that standard
surface rather than requiring a bespoke SDK:

- **Quality-ranked routing** — `model: "auto"` (or a named routing profile)
  selects and falls back across providers by measured quality/latency.
- **Structured-output salvage** — `response_format: json_schema` drives a native
  → coerced → repaired ladder so callers get schema-shaped JSON.
- **Admission control** — per-provider free-tier RPM/RPD buckets plus a
  per-consumer lane in front of them.
- **Per-consumer budgets** — minted keys carry `rpm_limit` / `rpd_limit`.
- **Rich attribution** — provider, model, fallback rank, latency, and credential
  come back as `X-LLM-Gateway-*` response headers. There is no additive body
  object carrying this metadata — a stock SDK that only reads the body never
  sees it; read the headers off the raw response instead.
- **Typed errors** — a stable error envelope
  (`all_models_exhausted` / `inventory_warming` / `gateway_misconfigured` /
  `gateway_error`) so clients can branch on failure modes.

The one thing the standard path does not carry — a validated Pydantic *instance*
and typed-exception ergonomics — is reconstructed **client-side**: the caller
hydrates `YourSchema.model_validate_json(...)` over the returned JSON, which is
the authoritative validation. Routing hints travel via the `model` field
(`"auto"` or a named routing profile) — **not** `extra_body`: nothing on the
gateway reads it today (`ChatCompletionRequest` is `extra="ignore"`, so unknown
body keys are silently dropped, not routed on). Metadata travels via response
headers; failures travel via the error envelope. See **Wire contract** below
for the full binding surface.

This convention (features-over-the-standard-surface, client-side hydration for
typed ergonomics) is backed by a deep-research survey of how
OpenRouter, Portkey, LiteLLM, and Bifrost expose non-standard capabilities over
the OpenAI wire format.

## Wire contract

This is the **binding reuse surface**: the part of the API other apps — and the
`motorcyclegearpicker` adapter specifically — should treat as a stable contract
rather than an implementation detail. `motorcyclegearpicker` vendors a
byte-identical copy of the exception/sentinel half of this in its
`_gateway_contract.py`; if anything below changes, that vendored copy needs a
matching migration. **This section, not that copy, is the source of truth.**

- **`model`** — `"auto"` (engine picks) or a known routing-profile name (see
  `ROUTING_PROFILE_DEFAULTS` in `llm_gateway/engine/model_pool_facade.py`, e.g.
  `smart_search` / `product_enrichment` / `data_extraction` / `narrative_quality`
  / `admin_summary`). Anything else is rejected `400` — provider/model pinning
  is unsupported in v1. There is no `extra_body` passthrough; routing hints
  travel *only* via `model`.
- **`response_format`** — `{"type": "json_object"}` (forces JSON mode, no
  schema) and `{"type": "json_schema", "json_schema": {"name": ..., "schema":
  ...}}` (the schema rides through to the engine's structured-output ladder)
  are both supported. Absent / `{"type": "text"}` is plain text.
- **Response headers** — `X-LLM-Gateway-Provider` / `-Model` / `-Duration-Ms`
  are always present on a success response; `-Fallback-Rank` / `-Credential`
  are present only when known (omitted rather than sent empty). This is the
  *only* place attribution metadata rides — there is no additive body object
  carrying it.
- **`usage_estimated: true`** — the one additive top-level body field that
  exists today. `usage.*` is a `ceil(len(text)/4)` heuristic, never a
  billed/metered count; there is no `x_llm_gateway` body object.
- **Error envelope** (engine/routing failures) —
  `{"error": {"type": ..., "code": ..., "message": ...}}` with `code` one of:

  | `code` | HTTP status | `type` |
  |---|---|---|
  | `all_models_exhausted` | 429 | `insufficient_quota` |
  | `inventory_warming` | 503 | `insufficient_quota` |
  | `gateway_misconfigured` | 500 | `server_error` |
  | `gateway_error` (fallback for anything unmapped) | 500 | `server_error` |

  Consumer auth/limit failures use FastAPI's own `{"detail": "..."}` shape
  instead (401 missing/invalid/disabled key; 429 consumer rate limit exceeded,
  with a `Retry-After` header) — official OpenAI SDKs still raise the right
  typed exception off the HTTP status alone, regardless of body shape.
- **`POST /v1/chat/can-generate`** — consumer-auth (same bearer key as
  `/v1/chat/completions`) pre-flight probe: "can the pool serve this right now?"
  Body: `required_capabilities` / `preferred_capabilities` (string lists) /
  `routing_profile` — all optional. Returns `{"can_generate": bool}`.
