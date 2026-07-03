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

Mint a consumer key against your running gateway (admin endpoint), then call it
like any OpenAI endpoint.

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
  come back as `X-LLM-Gateway-*` response headers (and an additive body field
  that stock SDKs ignore).
- **Typed errors** — a stable error envelope
  (`all_models_exhausted` / `inventory_warming` / `gateway_misconfigured` /
  `gateway_error`) so clients can branch on failure modes.

The one thing the standard path does not carry — a validated Pydantic *instance*
and typed-exception ergonomics — is reconstructed **client-side**: the caller
hydrates `YourSchema.model_validate_json(...)` over the returned JSON, which is
the authoritative validation. Extra routing hints travel via `extra_body`;
metadata travels via response headers; failures travel via the error envelope.

This convention (features-over-the-standard-surface, client-side hydration for
typed ergonomics) is backed by a deep-research survey of how
OpenRouter, Portkey, LiteLLM, and Bifrost expose non-standard capabilities over
the OpenAI wire format.
