"""free-llm-api-gateway: a self-hosted multi-provider free-tier LLM gateway.

Exposes an OpenAI-compatible ``/v1/chat/completions`` surface so any stock
OpenAI client can consume it by pointing ``base_url`` at the gateway and using a
minted consumer key. Differentiated features (quality-ranked routing,
structured-output salvage, admission control, per-consumer budgets, rich
attribution metadata, typed errors) ride over the standard surface via
``extra_body`` / response headers / a typed error envelope.
"""
