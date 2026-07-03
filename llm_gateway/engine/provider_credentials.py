"""Provider credential parsing for AI routing lanes."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any

from llm_gateway.settings import is_placeholder_secret as _is_placeholder_secret


PROVIDER_KEY_FIELDS: dict[str, tuple[str, ...]] = {
    "gemini": ("GEMINI_API_KEY",),
    "openrouter": ("OPENROUTER_API_KEY",),
    "nvidia": ("NVIDIA_API_KEY",),
    "mistral": ("MISTRAL_API_KEY",),
    "cerebras": ("CEREBRAS_API_KEY",),
    "opencodezen": ("OPENCODEZEN_API_KEY",),
    "groq": ("GROQ_API_KEY",),
    "cohere": ("COHERE_API_KEY",),
    "github_models": ("GITHUB_MODELS_TOKEN",),
    "huggingface": ("HUGGINGFACE_TOKEN",),
    "vercel_ai_gateway": ("VERCEL_AI_GATEWAY_API_KEY", "AI_GATEWAY_API_KEY"),
    "zai": ("ZAI_API_KEY",),
    "llm7": ("LLM7_API_KEY",),
    "kilocode": ("KILOCODE_API_KEY", "KILO_API_KEY"),
    "ollama_cloud": ("OLLAMA_API_KEY",),
}


@dataclass(frozen=True)
class ProviderCredential:
    provider: str
    api_key: str
    credential_id: str | None = None
    credential_label: str | None = None
    account_id: str | None = None


def split_credential_values(raw: str | None) -> list[str]:
    """Split comma/newline-separated secret config while preserving legacy single values."""
    values = [item.strip() for item in re.split(r"[,\r\n]+", raw or "") if item.strip()]
    return values


def _dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    deduped: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        deduped.append(value)
    return deduped


def _real_secret_values(raw: str | None) -> list[str]:
    return _dedupe(
        [value for value in split_credential_values(raw) if not _is_placeholder_secret(value)]
    )


def _credential_id(provider: str, api_key: str, account_id: str | None = None) -> str:
    digest = hashlib.sha256(
        f"{provider}\0{account_id or ''}\0{api_key}".encode("utf-8")
    ).hexdigest()
    return f"cred-{digest[:12]}"


def _credential_label(index: int, *, total: int, account_id: str | None = None) -> str | None:
    if total <= 1:
        return None
    return f"account/key {index + 1}" if account_id else f"key {index + 1}"


def _plain_credentials(provider: str, keys: list[str]) -> list[ProviderCredential]:
    total = len(keys)
    return [
        ProviderCredential(
            provider=provider,
            api_key=key,
            credential_id=_credential_id(provider, key) if total > 1 else None,
            credential_label=_credential_label(index, total=total),
        )
        for index, key in enumerate(keys)
    ]


def _paired_cloudflare_credentials(
    account_ids: list[str],
    keys: list[str],
) -> list[ProviderCredential]:
    if not account_ids or not keys:
        return []
    if len(account_ids) == 1:
        pairs = [(account_ids[0], key) for key in keys]
    elif len(keys) == 1:
        pairs = [(account_id, keys[0]) for account_id in account_ids]
    else:
        pairs = list(zip(account_ids, keys, strict=False))

    pairs = _dedupe([f"{account_id}\0{key}" for account_id, key in pairs])
    total = len(pairs)
    credentials: list[ProviderCredential] = []
    for index, pair in enumerate(pairs):
        account_id, key = pair.split("\0", 1)
        credentials.append(
            ProviderCredential(
                provider="cloudflare",
                api_key=key,
                account_id=account_id,
                credential_id=_credential_id("cloudflare", key, account_id)
                if total > 1
                else None,
                credential_label=_credential_label(index, total=total, account_id=account_id),
            )
        )
    return credentials


def credentials_for_settings(settings: Any, provider: str) -> list[ProviderCredential]:
    """Return safe credential lane metadata and secrets for a provider."""
    provider = provider.strip()
    if provider == "cloudflare":
        account_ids = _real_secret_values(getattr(settings, "CLOUDFLARE_ACCOUNT_ID", ""))
        keys = _real_secret_values(getattr(settings, "CLOUDFLARE_API_KEY", ""))
        return _paired_cloudflare_credentials(account_ids, keys)

    fields = PROVIDER_KEY_FIELDS.get(provider, ())
    keys: list[str] = []
    for field in fields:
        keys.extend(_real_secret_values(getattr(settings, field, "")))
        if keys and provider in {"vercel_ai_gateway", "kilocode"}:
            break
    return _plain_credentials(provider, _dedupe(keys))


def cloudflare_credential_warnings(settings: Any) -> list[str]:
    account_ids = _real_secret_values(getattr(settings, "CLOUDFLARE_ACCOUNT_ID", ""))
    keys = _real_secret_values(getattr(settings, "CLOUDFLARE_API_KEY", ""))
    if len(account_ids) > 1 and len(keys) > 1 and len(account_ids) != len(keys):
        return [
            (
                "CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_KEY must have matching "
                "value counts when both contain multiple values"
            )
        ]
    return []


def credential_public_payload(credential: ProviderCredential) -> dict[str, str | None]:
    return {
        "credential_id": credential.credential_id,
        "credential_label": credential.credential_label,
    }
