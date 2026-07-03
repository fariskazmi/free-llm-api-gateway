"""Provider-specific discovery adapters for the free-aware model registry."""

from __future__ import annotations

import time
from dataclasses import replace
from typing import Any

import httpx

from llm_gateway.settings import gateway_settings as settings
from llm_gateway.engine.model_registry import FreeStatus, ProviderModelRecord
from llm_gateway.engine.provider_credentials import (
    ProviderCredential,
    credentials_for_settings,
)


OPENAI_COMPATIBLE_CAPABILITIES = {"text", "json", "json_prompt"}
KILOCODE_MODEL_ID = "kilo-auto/free"
KILOCODE_DATA_HANDLING_WARNING = (
    "Kilo Auto Free may route prompts and outputs to upstream providers that log them; "
    "not suitable for production or sensitive data prompts."
)
ZAI_FREE_MODEL_METADATA: dict[str, dict[str, Any]] = {
    "glm-4.7-flash": {
        "display_name": "GLM-4.7-Flash",
        "context_window": 200_000,
        "max_output_tokens": 128_000,
    },
    "glm-4.5-flash": {
        "display_name": "GLM-4.5-Flash",
        "context_window": 128_000,
        "max_output_tokens": 96_000,
    },
    "glm-4-flash-250414": {
        "display_name": "GLM-4-Flash-250414",
        "context_window": 128_000,
        "max_output_tokens": None,
    },
}
OPENCODE_ZEN_ALWAYS_FREE_MODEL_IDS = {"big-pickle"}
GEMINI_AUDIO_MODEL_TERMS = ("tts", "audio", "lyria", "live")
GEMINI_IMAGE_MODEL_TERMS = ("imagen", "image", "nano banana", "banana")
GEMINI_VIDEO_MODEL_TERMS = ("veo", "video")
NON_CHAT_MODEL_TERMS = (
    "asr",
    "audio",
    "content-safety",
    "embed",
    "embedding",
    "guard",
    "guardrail",
    "moderation",
    "orpheus",
    "parse",
    "rerank",
    "retriever",
    "reward",
    "safeguard",
    "safety",
    "speech",
    "transcribe",
    "tts",
)
NON_CHAT_TAGS = {
    "content_filtering",
    "guardrails",
    "image_generation",
    "moderation",
    "safety",
}
CATALOG_CREDENTIAL_FALLBACK_STATUSES = {401, 402, 403, 429}


def _catalog_credentials(provider: str) -> list[ProviderCredential]:
    return credentials_for_settings(settings, provider)


def _first_catalog_credential(provider: str) -> ProviderCredential | None:
    credentials = _catalog_credentials(provider)
    return credentials[0] if credentials else None


def _auth_headers(credential: ProviderCredential | None) -> dict[str, str]:
    if credential is None:
        return {}
    return {"Authorization": f"Bearer {credential.api_key}"}


def _should_try_next_catalog_credential(exc: httpx.HTTPStatusError) -> bool:
    return exc.response.status_code in CATALOG_CREDENTIAL_FALLBACK_STATUSES


async def _get_json_with_catalog_credentials(
    provider: str,
    url: str,
    *,
    timeout: httpx.Timeout,
    headers: dict[str, str] | None = None,
    params: dict[str, Any] | None = None,
) -> Any:
    credentials = _catalog_credentials(provider)
    if not credentials:
        return None
    last_error: httpx.HTTPStatusError | None = None
    async with httpx.AsyncClient(timeout=timeout) as client:
        for credential in credentials:
            request_headers = {**_auth_headers(credential), **(headers or {})}
            try:
                if params is None:
                    response = await client.get(url, headers=request_headers)
                else:
                    response = await client.get(
                        url,
                        headers=request_headers,
                        params=params,
                    )
                response.raise_for_status()
            except httpx.HTTPStatusError as exc:
                if _should_try_next_catalog_credential(exc):
                    last_error = exc
                    continue
                raise
            return response.json()
    if last_error is not None:
        raise last_error
    return None


def _as_string_list(value: Any) -> list[str]:
    if isinstance(value, (list, tuple, set)):
        return [str(item) for item in value if item]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def _bool_capability(raw: dict[str, Any], *keys: str) -> bool:
    capabilities = raw.get("capabilities")
    for key in keys:
        if bool(raw.get(key)):
            return True
        if isinstance(capabilities, dict) and bool(capabilities.get(key)):
            return True
    return False


def _response_formats(raw: dict[str, Any]) -> set[str]:
    formats: set[str] = set()
    for key in (
        "native_response_formats",
        "supported_output_formats",
        "response_formats",
        "output_formats",
    ):
        formats.update(_as_string_list(raw.get(key)))
    if "json_schema" in formats:
        formats.add("json_object")
    return formats


def _normalized_capability_name(value: Any) -> str:
    return str(value).strip().lower().replace("-", "_").replace(" ", "_")


def _normalized_modalities(value: Any, *, default: set[str]) -> set[str]:
    modalities = {item.strip().lower() for item in _as_string_list(value) if item.strip()}
    return modalities or set(default)


def _is_text_generation_modalities(
    input_modalities: set[str], output_modalities: set[str]
) -> bool:
    return "text" in input_modalities and output_modalities == {"text"}


def _looks_like_non_chat_model(
    model_id: str,
    display_name: str | None = None,
    *,
    tags: list[str] | tuple[str, ...] | set[str] = (),
    description: str | None = None,
) -> bool:
    tag_values = {_normalized_capability_name(tag) for tag in tags}
    if tag_values & NON_CHAT_TAGS:
        return True
    label = f"{model_id} {display_name or ''} {description or ''}".lower().replace("_", "-")
    return any(term in label for term in NON_CHAT_MODEL_TERMS)


def _capability_values(raw: dict[str, Any]) -> set[str]:
    capabilities = raw.get("capabilities")
    values: set[str] = set()
    if isinstance(capabilities, dict):
        for key, enabled in capabilities.items():
            if enabled:
                values.add(_normalized_capability_name(key))
    else:
        values.update(_normalized_capability_name(item) for item in _as_string_list(capabilities))
    return {value for value in values if value}


def _first_int(*values: Any) -> int | None:
    for value in values:
        if value is None:
            continue
        try:
            return int(value)
        except (TypeError, ValueError):
            continue
    return None


def _cloudflare_property(raw: dict[str, Any], property_id: str) -> Any:
    properties = raw.get("properties")
    if not isinstance(properties, list):
        return None
    for item in properties:
        if isinstance(item, dict) and item.get("property_id") == property_id:
            return item.get("value")
    return None


def _truthy_string(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() == "true"
    return bool(value)


def _gemini_modalities(
    model_id: str, display_name: str | None, methods: set[str]
) -> tuple[set[str], set[str]]:
    label = f"{model_id} {display_name or ''}".lower().replace("_", "-")
    if "embedcontent" in methods or "embedding" in label:
        return {"text"}, {"embedding"}
    if any(term in label for term in GEMINI_VIDEO_MODEL_TERMS):
        return {"text"}, {"video"}
    if any(term in label for term in GEMINI_AUDIO_MODEL_TERMS):
        input_modalities = {"text", "audio"} if "native-audio" in label else {"text"}
        return input_modalities, {"audio"}
    if any(term in label for term in GEMINI_IMAGE_MODEL_TERMS):
        return {"text", "image"}, {"image"}
    return {"text"}, {"text"}


class ProviderAdapter:
    provider: str

    async def list_models(self) -> list[dict[str, Any]]:
        raise NotImplementedError

    def normalize(self, raw: dict[str, Any]) -> ProviderModelRecord:
        raise NotImplementedError

    async def records(self) -> list[ProviderModelRecord]:
        return [self.normalize(raw) for raw in await self.list_models()]


class OpenRouterAdapter(ProviderAdapter):
    provider = "openrouter"

    def __init__(self) -> None:
        self._key_metadata: dict[str, Any] = {}

    async def list_models(self) -> list[dict[str, Any]]:
        base_url = settings.OPENROUTER_BASE_URL.rstrip("/")
        url = base_url + "/models?output_modalities=all"
        timeout = httpx.Timeout(connect=10, read=30, write=10, pool=10)
        credentials = _catalog_credentials(self.provider)
        last_error: httpx.HTTPStatusError | None = None
        async with httpx.AsyncClient(timeout=timeout) as client:
            for credential in credentials:
                headers = {
                    **_auth_headers(credential),
                    "Content-Type": "application/json",
                }
                try:
                    response = await client.get(url, headers=headers)
                    response.raise_for_status()
                except httpx.HTTPStatusError as exc:
                    if _should_try_next_catalog_credential(exc):
                        last_error = exc
                        continue
                    raise
                try:
                    key_response = await client.get(
                        base_url + "/key",
                        headers={
                            **_auth_headers(credential),
                            "Content-Type": "application/json",
                        },
                    )
                    if getattr(key_response, "status_code", 200) < 400:
                        key_json = key_response.json()
                        if isinstance(key_json, dict):
                            self._key_metadata = key_json.get("data", key_json)
                except Exception:
                    self._key_metadata = {}
                return response.json().get("data", [])
        if last_error is not None:
            raise last_error
        return []

    async def records(self) -> list[ProviderModelRecord]:
        base_records = [self.normalize(raw) for raw in await self.list_models()]
        expanded: list[ProviderModelRecord] = []
        endpoint_expansions = 0
        endpoint_expansion_limit = max(1, settings.AI_CERTIFICATION_FULL_MAX_MODELS)
        for record in base_records:
            if record.free_status != FreeStatus.EXPLICIT_FREE:
                expanded.append(record)
                continue
            if endpoint_expansions >= endpoint_expansion_limit:
                expanded.append(self._unresolved_endpoint_record(record))
                continue
            endpoint_expansions += 1
            endpoints = await self._list_endpoints(record.model_id)
            endpoint_records = [
                self._record_for_endpoint(record, endpoint)
                for endpoint in endpoints
                if self._endpoint_is_zero_price(endpoint)
            ]
            resolved_routes = [route for route in endpoint_records if route is not None]
            expanded.extend(
                resolved_routes or [self._unresolved_endpoint_record(record)]
            )
        return expanded

    @staticmethod
    def _unresolved_endpoint_record(record: ProviderModelRecord) -> ProviderModelRecord:
        return replace(
            record,
            free_status=FreeStatus.UNKNOWN,
            free_reason=(
                "OpenRouter zero-price provider endpoint was not resolved; "
                "requires pinned endpoint certification before free routing"
            ),
            route_id=None,
            route_label=None,
        )

    async def _list_endpoints(self, model_id: str) -> list[dict[str, Any]]:
        base_url = settings.OPENROUTER_BASE_URL.rstrip("/")
        url = f"{base_url}/models/{model_id}/endpoints"
        timeout = httpx.Timeout(connect=10, read=30, write=10, pool=10)
        credential = _first_catalog_credential(self.provider)
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.get(
                    url,
                    headers={
                        **_auth_headers(credential),
                        "Content-Type": "application/json",
                    },
                )
                response.raise_for_status()
            payload = response.json()
        except Exception:
            return []
        data = payload.get("data", payload) if isinstance(payload, dict) else payload
        if isinstance(data, dict):
            endpoints = data.get("endpoints") or data.get("data") or []
        else:
            endpoints = data
        return [endpoint for endpoint in endpoints if isinstance(endpoint, dict)]

    @staticmethod
    def _endpoint_is_zero_price(endpoint: dict[str, Any]) -> bool:
        pricing = endpoint.get("pricing") if isinstance(endpoint.get("pricing"), dict) else {}
        return OpenRouterAdapter._pricing_is_all_zero(pricing)

    @staticmethod
    def _pricing_is_all_zero(pricing: dict[str, Any]) -> bool:
        """True only when EVERY advertised pricing component is zero.

        Image/multimodal models advertise prompt/completion "0" while charging
        via image/image_token/image_output/request components, so a
        prompt+completion-only gate mislabels them explicit-free. Prompt and
        completion must be explicitly zero; every other component must be
        absent, blank (""/None is OpenRouter's not-applicable encoding), or
        parse to zero — any other unparseable value counts as priced."""
        if not OpenRouterAdapter._price_is_zero(pricing.get("prompt", "1")):
            return False
        if not OpenRouterAdapter._price_is_zero(pricing.get("completion", "1")):
            return False
        for key, value in pricing.items():
            if key in ("prompt", "completion") or value in (None, ""):
                continue
            if not OpenRouterAdapter._price_is_zero(value):
                return False
        return True

    @staticmethod
    def _price_is_zero(value: Any) -> bool:
        try:
            return float(str(value)) == 0.0
        except (TypeError, ValueError):
            return False

    def _record_for_endpoint(
        self, record: ProviderModelRecord, endpoint: dict[str, Any]
    ) -> ProviderModelRecord | None:
        slug = str(
            endpoint.get("provider_slug")
            or endpoint.get("provider")
            or endpoint.get("provider_name")
            or endpoint.get("name")
            or ""
        ).strip()
        if not slug:
            return None
        label = str(endpoint.get("provider_name") or endpoint.get("name") or slug)
        supported_parameters = {
            _normalized_capability_name(parameter)
            for parameter in _as_string_list(endpoint.get("supported_parameters"))
        }
        native_response_formats = set(record.native_response_formats)
        capabilities = set(record.capabilities)
        if "text" in capabilities:
            if supported_parameters & {"response_format", "structured_outputs"}:
                native_response_formats.add("json_object")
            if supported_parameters & {"json_schema", "structured_outputs"}:
                native_response_formats.update({"json_schema", "json_object"})
            capabilities.update(native_response_formats)
        provider_metadata = dict(record.provider_metadata)
        provider_metadata.update(
            {
                "openrouter_provider_slug": slug,
                "openrouter_provider_name": label,
                "openrouter_endpoint": {
                    key: value
                    for key, value in endpoint.items()
                    if key not in {"pricing", "supported_parameters"}
                },
                "pricing": endpoint.get("pricing", provider_metadata.get("pricing", {})),
                "supported_parameters": sorted(
                    set(provider_metadata.get("supported_parameters") or [])
                    | supported_parameters
                ),
            }
        )
        return replace(
            record,
            capabilities=capabilities,
            native_response_formats=native_response_formats,
            source="api:endpoint",
            free_status=FreeStatus.EXPLICIT_FREE,
            free_reason=f"OpenRouter provider endpoint {label} has zero pricing for every component",
            route_id=f"{record.model_id}@{slug}",
            route_label=f"{record.display_name or record.model_id} via {label}",
            provider_metadata=provider_metadata,
        )

    def normalize(self, raw: dict[str, Any]) -> ProviderModelRecord:
        pricing = raw.get("pricing") if isinstance(raw.get("pricing"), dict) else {}
        is_free = self._pricing_is_all_zero(pricing)
        architecture = raw.get("architecture") if isinstance(raw.get("architecture"), dict) else {}
        top_provider = raw.get("top_provider") if isinstance(raw.get("top_provider"), dict) else {}
        per_request_limits = (
            raw.get("per_request_limits") if isinstance(raw.get("per_request_limits"), dict) else {}
        )
        input_modalities = _normalized_modalities(
            architecture.get("input_modalities") or raw.get("input_modalities"),
            default={"text"},
        )
        output_modalities = _normalized_modalities(
            architecture.get("output_modalities") or raw.get("output_modalities"),
            default={"text"},
        )
        is_text_generation = _is_text_generation_modalities(
            input_modalities, output_modalities
        ) and not _looks_like_non_chat_model(
            str(raw.get("id") or ""),
            raw.get("name"),
            description=raw.get("description"),
        )
        supported_parameters = {
            _normalized_capability_name(parameter)
            for parameter in _as_string_list(raw.get("supported_parameters"))
        }
        native_response_formats = _response_formats(raw) if is_text_generation else set()
        capabilities = set(OPENAI_COMPATIBLE_CAPABILITIES) if is_text_generation else set()
        if is_text_generation and supported_parameters & {
            "response_format",
            "structured_outputs",
        }:
            native_response_formats.add("json_object")
        if is_text_generation and supported_parameters & {
            "json_schema",
            "structured_outputs",
        }:
            native_response_formats.update({"json_schema", "json_object"})
        capabilities.update(native_response_formats)
        if is_text_generation and supported_parameters & {
            "tools",
            "tool_choice",
            "function_calling",
        }:
            capabilities.add("tool_calling")
        if "image" in input_modalities:
            capabilities.add("vision_input")
        return ProviderModelRecord(
            provider=self.provider,
            model_id=str(raw.get("id") or ""),
            display_name=raw.get("name"),
            capabilities=capabilities,
            context_window=_first_int(
                raw.get("context_length"), top_provider.get("context_length")
            ),
            free_status=FreeStatus.EXPLICIT_FREE if is_free else FreeStatus.UNKNOWN,
            free_reason=(
                "pricing shows zero cost for every component"
                if is_free
                else "OpenRouter pricing metadata did not show zero cost for every component"
            ),
            source="api",
            last_seen_at=time.time(),
            input_modalities=input_modalities,
            output_modalities=output_modalities,
            native_response_formats=native_response_formats,
            max_output_tokens=_first_int(
                top_provider.get("max_completion_tokens"),
                top_provider.get("max_output_tokens"),
                raw.get("max_output_tokens"),
            ),
            supports_tools="tool_calling" in capabilities,
            provider_metadata={
                **({"key": self._key_metadata} if self._key_metadata else {}),
                "architecture": architecture,
                "top_provider": top_provider,
                "per_request_limits": per_request_limits,
                "supported_parameters": sorted(supported_parameters),
                "pricing": pricing,
                "expiration_date": raw.get("expiration_date"),
            },
        )


class GroqAdapter(ProviderAdapter):
    provider = "groq"

    async def list_models(self) -> list[dict[str, Any]]:
        url = settings.GROQ_BASE_URL.rstrip("/") + "/models"
        timeout = httpx.Timeout(connect=10, read=30, write=10, pool=10)
        payload = await _get_json_with_catalog_credentials(
            self.provider,
            url,
            timeout=timeout,
            headers={"Content-Type": "application/json"},
        )
        return payload.get("data", []) if isinstance(payload, dict) else []

    def normalize(self, raw: dict[str, Any]) -> ProviderModelRecord:
        model_id = str(raw.get("id") or "")
        is_specialized = _looks_like_non_chat_model(model_id, raw.get("owned_by"))
        disabled_reason = (
            "inactive"
            if raw.get("active") is False
            else "not_chat_model"
            if is_specialized
            else None
        )
        return ProviderModelRecord(
            provider=self.provider,
            model_id=model_id,
            display_name=raw.get("owned_by") or model_id,
            capabilities=set() if is_specialized else set(OPENAI_COMPATIBLE_CAPABILITIES),
            context_window=raw.get("context_window"),
            free_status=FreeStatus.ACCOUNT_QUOTA_FREE,
            free_reason="Groq catalog model requires certification before free routing",
            source="api",
            last_seen_at=time.time(),
            disabled_reason=disabled_reason,
        )


class NvidiaAdapter(ProviderAdapter):
    provider = "nvidia"

    async def list_models(self) -> list[dict[str, Any]]:
        url = settings.NVIDIA_BASE_URL.rstrip("/") + "/models"
        timeout = httpx.Timeout(connect=10, read=30, write=10, pool=10)
        payload = await _get_json_with_catalog_credentials(
            self.provider,
            url,
            timeout=timeout,
            headers={"Content-Type": "application/json"},
        )
        if not isinstance(payload, dict):
            return []
        return payload.get("data", payload.get("models", []))

    def normalize(self, raw: dict[str, Any]) -> ProviderModelRecord:
        model_id = str(raw.get("id") or raw.get("name") or raw.get("model") or "")
        display_name = raw.get("owned_by") or raw.get("name") or model_id
        is_specialized = _looks_like_non_chat_model(
            model_id,
            str(display_name),
            tags=_as_string_list(raw.get("tags")),
            description=raw.get("description"),
        )
        supported_parameters = {
            _normalized_capability_name(parameter)
            for parameter in _as_string_list(raw.get("supported_parameters"))
        }
        native_response_formats = set() if is_specialized else _response_formats(raw)
        if not is_specialized and supported_parameters & {
            "response_format",
            "structured_outputs",
        }:
            native_response_formats.add("json_object")
        if not is_specialized and supported_parameters & {
            "json_schema",
            "structured_outputs",
        }:
            native_response_formats.update({"json_schema", "json_object"})
        capabilities = set() if is_specialized else set(OPENAI_COMPATIBLE_CAPABILITIES)
        capabilities.update(native_response_formats)
        if not is_specialized and supported_parameters & {
            "tools",
            "tool_choice",
            "function_calling",
        }:
            capabilities.add("tool_calling")
        return ProviderModelRecord(
            provider=self.provider,
            model_id=model_id,
            display_name=display_name,
            capabilities=capabilities,
            context_window=_first_int(
                raw.get("context_window"),
                raw.get("context_length"),
                raw.get("max_model_len"),
            ),
            free_status=FreeStatus.ACCOUNT_QUOTA_FREE,
            free_reason="NVIDIA catalog model requires certification before free routing",
            source="api",
            last_seen_at=time.time(),
            disabled_reason="not_chat_model" if is_specialized else None,
            native_response_formats=native_response_formats,
            supports_tools="tool_calling" in capabilities,
            max_output_tokens=_first_int(
                raw.get("max_output_tokens"),
                raw.get("max_completion_tokens"),
            ),
            provider_metadata={
                "supported_parameters": sorted(supported_parameters),
                "raw_object": raw.get("object"),
            },
        )


class GeminiAdapter(ProviderAdapter):
    provider = "gemini"

    async def list_models(self) -> list[dict[str, Any]]:
        credentials = _catalog_credentials(self.provider)
        if not credentials:
            return []
        url = "https://generativelanguage.googleapis.com/v1beta/models"
        timeout = httpx.Timeout(connect=10, read=30, write=10, pool=10)
        last_error: httpx.HTTPStatusError | None = None
        async with httpx.AsyncClient(timeout=timeout) as client:
            for credential in credentials:
                try:
                    # Send the key in a header, not the URL query string. On an
                    # HTTP error httpx includes the request URL in str(exc); a
                    # ?key=<live key> there leaks into stored fetch-errors and the
                    # admin inventory API. Headers are not included in that string.
                    response = await client.get(
                        url, headers={"x-goog-api-key": credential.api_key}
                    )
                    response.raise_for_status()
                except httpx.HTTPStatusError as exc:
                    if _should_try_next_catalog_credential(exc):
                        last_error = exc
                        continue
                    raise
                return response.json().get("models", [])
        if last_error is not None:
            raise last_error
        return []

    def normalize(self, raw: dict[str, Any]) -> ProviderModelRecord:
        model_id = str(raw.get("name") or "").removeprefix("models/")
        display_name = raw.get("displayName")
        methods = {
            str(method).strip().lower()
            for method in _as_string_list(raw.get("supportedGenerationMethods"))
        }
        input_modalities, output_modalities = _gemini_modalities(
            model_id, display_name, methods
        )
        is_text_generation = (
            "generatecontent" in methods
            and _is_text_generation_modalities(input_modalities, output_modalities)
        )
        return ProviderModelRecord(
            provider=self.provider,
            model_id=model_id,
            display_name=display_name,
            capabilities=set(OPENAI_COMPATIBLE_CAPABILITIES)
            if is_text_generation
            else set(),
            context_window=raw.get("inputTokenLimit"),
            free_status=FreeStatus.ACCOUNT_QUOTA_FREE,
            free_reason="Gemini free tier is account/project quota based",
            source="api",
            last_seen_at=time.time(),
            input_modalities=input_modalities,
            output_modalities=output_modalities,
            max_output_tokens=raw.get("outputTokenLimit"),
            provider_metadata={"supported_generation_methods": sorted(methods)},
        )


class CloudflareAdapter(ProviderAdapter):
    provider = "cloudflare"

    async def list_models(self) -> list[dict[str, Any]]:
        credentials = _catalog_credentials(self.provider)
        if not credentials:
            return []
        timeout = httpx.Timeout(connect=10, read=30, write=10, pool=10)
        last_error: httpx.HTTPStatusError | None = None
        async with httpx.AsyncClient(timeout=timeout) as client:
            for credential in credentials:
                if not credential.account_id:
                    continue
                account_id = credential.account_id
                url = (
                    "https://api.cloudflare.com/client/v4/accounts/"
                    f"{account_id}/ai/models/search"
                )
                try:
                    response = await client.get(
                        url,
                        headers={
                            **_auth_headers(credential),
                            "Content-Type": "application/json",
                        },
                    )
                    response.raise_for_status()
                except httpx.HTTPStatusError as exc:
                    if _should_try_next_catalog_credential(exc):
                        last_error = exc
                        continue
                    raise
                result = response.json().get("result", [])
                return result if isinstance(result, list) else []
        if last_error is not None:
            raise last_error
        return []

    def normalize(self, raw: dict[str, Any]) -> ProviderModelRecord:
        model_name = str(raw.get("name") or raw.get("id") or "")
        catalog_id = str(raw.get("id") or "")
        task = raw.get("task") if isinstance(raw.get("task"), dict) else {}
        task_name = str(task.get("name") or "").strip().lower()
        is_specialized = _looks_like_non_chat_model(
            model_name,
            model_name,
            tags=_as_string_list(raw.get("tags")),
            description=raw.get("description"),
        )
        capabilities: set[str] = set()
        if task_name == "text generation" and not is_specialized:
            capabilities.update(OPENAI_COMPATIBLE_CAPABILITIES)

        context_window = _first_int(
            raw.get("context_window"),
            raw.get("contextWindow"),
            _cloudflare_property(raw, "context_window"),
            _cloudflare_property(raw, "max_input_length"),
        )
        supports_tools = _truthy_string(_cloudflare_property(raw, "function_calling"))
        if supports_tools and not is_specialized:
            capabilities.add("tool_calling")
        input_modalities = {"text"}
        if _truthy_string(_cloudflare_property(raw, "vision")) and not is_specialized:
            input_modalities.add("image")
            capabilities.add("vision_input")

        return ProviderModelRecord(
            provider=self.provider,
            model_id=model_name,
            display_name=model_name,
            capabilities=capabilities,
            context_window=context_window,
            free_status=FreeStatus.ACCOUNT_QUOTA_FREE,
            free_reason="Workers AI free use is daily account allowance based",
            source="api",
            last_seen_at=time.time(),
            disabled_reason="not_chat_model" if is_specialized else None,
            input_modalities=input_modalities,
            supports_tools=supports_tools,
            route_id=model_name,
            route_label=model_name,
            provider_metadata={
                "catalog_id": catalog_id,
                "task": task,
                "tags": raw.get("tags") or [],
                "properties": raw.get("properties") or [],
            },
        )


class MistralAdapter(ProviderAdapter):
    provider = "mistral"

    async def list_models(self) -> list[dict[str, Any]]:
        url = settings.MISTRAL_BASE_URL.rstrip("/") + "/models"
        timeout = httpx.Timeout(connect=10, read=30, write=10, pool=10)
        payload = await _get_json_with_catalog_credentials(
            self.provider,
            url,
            timeout=timeout,
            headers={"Content-Type": "application/json"},
        )
        if not isinstance(payload, dict):
            return []
        return payload.get("data", payload.get("models", []))

    def normalize(self, raw: dict[str, Any]) -> ProviderModelRecord:
        model_id = str(raw.get("id") or raw.get("name") or "")
        raw_capabilities = raw.get("capabilities")
        capability_map = raw_capabilities if isinstance(raw_capabilities, dict) else {}
        capabilities = set(OPENAI_COMPATIBLE_CAPABILITIES)
        native_response_formats = _response_formats(raw)
        if capability_map.get("function_calling") or capability_map.get("tool_calling"):
            capabilities.add("tool_calling")
        if capability_map.get("vision"):
            capabilities.add("vision_input")
        if capability_map.get("json_mode") or capability_map.get("response_format"):
            native_response_formats.add("json_object")
        capabilities.update(native_response_formats)
        chat_capable = capability_map.get("completion_chat", True)
        return ProviderModelRecord(
            provider=self.provider,
            model_id=model_id,
            display_name=raw.get("name") or model_id,
            capabilities=capabilities,
            context_window=_first_int(
                raw.get("max_context_length"),
                raw.get("context_window"),
                raw.get("context_length"),
            ),
            free_status=FreeStatus.ACCOUNT_QUOTA_FREE,
            free_reason="Mistral catalog model requires certification before free routing",
            source="api",
            last_seen_at=time.time(),
            disabled_reason=None if chat_capable else "not_chat_model",
            native_response_formats=native_response_formats,
            supports_tools="tool_calling" in capabilities,
            input_modalities={"text", "image"} if "vision_input" in capabilities else {"text"},
            provider_metadata={
                "capabilities": capability_map,
                "created": raw.get("created"),
                "owned_by": raw.get("owned_by"),
            },
        )


class CerebrasAdapter(ProviderAdapter):
    provider = "cerebras"

    async def list_models(self) -> list[dict[str, Any]]:
        url = settings.CEREBRAS_BASE_URL.rstrip("/") + "/models"
        timeout = httpx.Timeout(connect=10, read=30, write=10, pool=10)
        payload = await _get_json_with_catalog_credentials(
            self.provider,
            url,
            timeout=timeout,
        )
        return payload.get("data", []) if isinstance(payload, dict) else []

    def normalize(self, raw: dict[str, Any]) -> ProviderModelRecord:
        model_id = str(raw.get("id") or "")
        return ProviderModelRecord(
            provider=self.provider,
            model_id=model_id,
            display_name=model_id,
            capabilities=set(OPENAI_COMPATIBLE_CAPABILITIES),
            context_window=raw.get("context_window"),
            free_status=FreeStatus.PLAN_ALLOWLIST_FREE,
            free_reason="Cerebras developer-tier capacity is usable when the configured key accepts calls",
            source="api",
            last_seen_at=time.time(),
        )


class OpenCodeZenAdapter(ProviderAdapter):
    provider = "opencodezen"

    async def list_models(self) -> list[dict[str, Any]]:
        url = settings.OPENCODEZEN_BASE_URL.rstrip("/") + "/models"
        timeout = httpx.Timeout(connect=10, read=30, write=10, pool=10)
        payload = await _get_json_with_catalog_credentials(
            self.provider,
            url,
            timeout=timeout,
        )
        if isinstance(payload, dict):
            models = payload.get("data") or payload.get("models") or []
            return models if isinstance(models, list) else []
        return payload if isinstance(payload, list) else []

    def normalize(self, raw: dict[str, Any]) -> ProviderModelRecord:
        model_id = str(raw.get("id") or "")
        is_free_model = model_id.endswith("-free") or model_id in OPENCODE_ZEN_ALWAYS_FREE_MODEL_IDS
        free_status = FreeStatus.EXPLICIT_FREE if is_free_model else FreeStatus.UNKNOWN
        free_reason = (
            "OpenCode Zen catalog model is documented as free"
            if is_free_model
            else "OpenCode Zen catalog model is not documented as free"
        )
        return ProviderModelRecord(
            provider=self.provider,
            model_id=model_id,
            display_name=model_id,
            capabilities=set(OPENAI_COMPATIBLE_CAPABILITIES) if is_free_model else {"text"},
            context_window=raw.get("context_window"),
            free_status=free_status,
            free_reason=free_reason,
            source="api",
            last_seen_at=time.time(),
            route_id=model_id,
            route_label=model_id,
            provider_metadata={
                "object": raw.get("object"),
                "created": raw.get("created"),
                "owned_by": raw.get("owned_by"),
                "raw": {key: value for key, value in raw.items() if key != "id"},
            },
        )


class CohereAdapter(ProviderAdapter):
    provider = "cohere"

    @staticmethod
    def _models_base_url() -> str:
        base_url = settings.COHERE_BASE_URL.rstrip("/")
        if base_url.endswith("/v2"):
            return base_url[:-3] + "/v1"
        return base_url

    async def list_models(self) -> list[dict[str, Any]]:
        url = self._models_base_url().rstrip("/") + "/models"
        timeout = httpx.Timeout(connect=10, read=30, write=10, pool=10)
        credentials = _catalog_credentials(self.provider)
        if not credentials:
            return []
        last_error: httpx.HTTPStatusError | None = None
        models: list[dict[str, Any]] = []
        async with httpx.AsyncClient(timeout=timeout) as client:
            for credential in credentials:
                headers = {
                    **_auth_headers(credential),
                    "Content-Type": "application/json",
                }
                params: dict[str, Any] = {"endpoint": "chat", "page_size": 1000}
                models = []
                try:
                    while True:
                        response = await client.get(url, headers=headers, params=params)
                        response.raise_for_status()
                        payload = response.json()
                        models.extend(
                            item
                            for item in payload.get("models", [])
                            if isinstance(item, dict)
                        )
                        next_page_token = payload.get("next_page_token")
                        if not next_page_token:
                            break
                        params = {**params, "page_token": next_page_token}
                except httpx.HTTPStatusError as exc:
                    if _should_try_next_catalog_credential(exc):
                        last_error = exc
                        continue
                    raise
                return models
        if last_error is not None:
            raise last_error
        return models

    def normalize(self, raw: dict[str, Any]) -> ProviderModelRecord:
        model_id = str(raw.get("name") or raw.get("id") or "")
        endpoints = set(_as_string_list(raw.get("endpoints")))
        default_endpoints = set(_as_string_list(raw.get("default_endpoints")))
        features = {_normalized_capability_name(feature) for feature in _as_string_list(raw.get("features"))}
        capabilities = {"text", "json", "json_prompt"}
        if features & {"tools", "tool_use", "tool_calling"}:
            capabilities.add("tool_calling")
        if features & {"vision", "image", "image_input"}:
            capabilities.add("vision_input")
        return ProviderModelRecord(
            provider=self.provider,
            model_id=model_id,
            display_name=model_id,
            capabilities=capabilities,
            context_window=_first_int(
                raw.get("context_length"),
                raw.get("context_window"),
                raw.get("max_context_length"),
            ),
            free_status=FreeStatus.ACCOUNT_QUOTA_FREE,
            free_reason="Cohere catalog model requires certification before free routing",
            source="api",
            last_seen_at=time.time(),
            disabled_reason=None
            if "chat" in endpoints or "chat" in default_endpoints
            else "not_chat_model",
            supports_tools="tool_calling" in capabilities,
            input_modalities={"text", "image"} if "vision_input" in capabilities else {"text"},
            provider_metadata={
                "endpoints": sorted(endpoints),
                "default_endpoints": sorted(default_endpoints),
                "features": sorted(features),
                "is_deprecated": raw.get("is_deprecated"),
                "finetuned": raw.get("finetuned"),
            },
        )


class GitHubModelsAdapter(ProviderAdapter):
    provider = "github_models"

    async def list_models(self) -> list[dict[str, Any]]:
        url = settings.GITHUB_MODELS_BASE_URL.rstrip("/") + "/catalog/models"
        timeout = httpx.Timeout(connect=10, read=30, write=10, pool=10)
        data = await _get_json_with_catalog_credentials(
            self.provider,
            url,
            timeout=timeout,
            headers={
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2026-03-10",
            },
        )
        if isinstance(data, dict):
            return data.get("models") or data.get("data") or []
        return data if isinstance(data, list) else []

    def normalize(self, raw: dict[str, Any]) -> ProviderModelRecord:
        model_id = str(raw.get("id") or raw.get("name") or "")
        display_name = raw.get("display_name") or raw.get("name")
        limits = raw.get("limits") if isinstance(raw.get("limits"), dict) else {}
        formats = _response_formats(raw)
        capability_values = _capability_values(raw)
        if "json_schema" in capability_values:
            formats.update({"json_schema", "json_object"})
        if "json_object" in capability_values:
            formats.add("json_object")
        capabilities = set(OPENAI_COMPATIBLE_CAPABILITIES)
        capabilities.update(formats)
        capabilities.update(
            value
            for value in capability_values
            if value in {"tool_calling", "streaming", "vision_input"}
        )
        if (
            _bool_capability(raw, "tool_calling", "tools", "supports_tools")
            or "tool_calling" in capability_values
        ):
            capabilities.add("tool_calling")
        if (
            _bool_capability(raw, "streaming", "supports_streaming")
            or "streaming" in capability_values
        ):
            capabilities.add("streaming")
        tags = _as_string_list(raw.get("tags"))
        if any("json" in tag.lower() for tag in tags):
            capabilities.add("json_object")
        modalities = raw.get("modalities") if isinstance(raw.get("modalities"), dict) else {}
        input_modalities = set(
            _as_string_list(
                raw.get("supported_input_modalities")
                or raw.get("input_modalities")
                or modalities.get("input")
            )
            or ["text"]
        )
        output_modalities = set(
            _as_string_list(
                raw.get("supported_output_modalities")
                or raw.get("output_modalities")
                or modalities.get("output")
            )
            or ["text"]
        )
        is_text_generation = _is_text_generation_modalities(
            input_modalities, output_modalities
        )
        is_specialized = _looks_like_non_chat_model(
            model_id,
            display_name,
            tags=tags,
            description=raw.get("description"),
        )
        if not is_text_generation or is_specialized:
            capabilities = set()
            formats = set()
        elif "image" in input_modalities:
            capabilities.add("vision_input")
        return ProviderModelRecord(
            provider=self.provider,
            model_id=model_id,
            display_name=display_name,
            capabilities=capabilities,
            context_window=_first_int(limits.get("max_input_tokens"), raw.get("context_window")),
            free_status=FreeStatus.ACCOUNT_QUOTA_FREE,
            free_reason="GitHub Models included use is account or organization quota based",
            source="api",
            last_seen_at=time.time(),
            disabled_reason="not_chat_model"
            if (not is_text_generation or is_specialized)
            else None,
            rate_limit_tier=raw.get("rate_limit_tier"),
            input_modalities=input_modalities,
            output_modalities=output_modalities,
            native_response_formats=formats,
            max_output_tokens=_first_int(
                limits.get("max_output_tokens"), raw.get("max_output_tokens")
            ),
            supports_streaming="streaming" in capabilities,
            supports_tools="tool_calling" in capabilities,
            provider_metadata={
                "publisher": raw.get("publisher"),
                "tags": tags,
                "catalog_capabilities": sorted(capability_values),
            },
        )


class HuggingFaceAdapter(ProviderAdapter):
    provider = "huggingface"

    async def list_models(self) -> list[dict[str, Any]]:
        url = settings.HUGGINGFACE_BASE_URL.rstrip("/") + "/models"
        timeout = httpx.Timeout(connect=10, read=30, write=10, pool=10)
        credentials = _catalog_credentials(self.provider)
        if not credentials:
            return []
        last_error: httpx.HTTPStatusError | None = None
        async with httpx.AsyncClient(timeout=timeout) as client:
            for credential in credentials:
                try:
                    response = await client.get(
                        url,
                        headers={
                            **_auth_headers(credential),
                            "Content-Type": "application/json",
                        },
                    )
                    response.raise_for_status()
                except httpx.HTTPStatusError as exc:
                    if _should_try_next_catalog_credential(exc):
                        last_error = exc
                        continue
                    raise
                except Exception:
                    continue
                data = response.json()
                if isinstance(data, dict):
                    models = data.get("data") or data.get("models") or []
                else:
                    models = data if isinstance(data, list) else []
                if models:
                    return models
                hub_models = await self._hub_models(client, credential)
                if hub_models:
                    return hub_models
        if last_error is not None:
            raise last_error
        return []

    async def _hub_models(
        self,
        client: httpx.AsyncClient,
        credential: ProviderCredential,
    ) -> list[dict[str, Any]]:
        allowed_providers = set(settings.ai_huggingface_routed_provider_allowlist)
        try:
            response = await client.get(
                "https://huggingface.co/api/models",
                headers=_auth_headers(credential),
                params={
                    "limit": "50",
                    "full": "true",
                    "pipeline_tag": "text-generation",
                },
            )
            response.raise_for_status()
            data = response.json()
        except Exception:
            return []
        models = (
            data
            if isinstance(data, list)
            else data.get("models", [])
            if isinstance(data, dict)
            else []
        )
        filtered = []
        for model in models:
            if not isinstance(model, dict):
                continue
            mapping = model.get("inferenceProviderMapping")
            if not isinstance(mapping, dict) or not mapping:
                continue
            if allowed_providers and not (set(mapping.keys()) & allowed_providers):
                continue
            filtered.append(model)
        return filtered

    def normalize(self, raw: dict[str, Any]) -> ProviderModelRecord:
        model_id = str(raw.get("id") or raw.get("modelId") or "")
        mapping = raw.get("inferenceProviderMapping")
        source = "hub_mapping" if isinstance(mapping, dict) and mapping else "api"
        allowed_providers = set(settings.ai_huggingface_routed_provider_allowlist)
        routed_providers = (
            set(mapping.keys())
            if isinstance(mapping, dict)
            else {"hf-inference"}
        )
        allowed_matches = routed_providers & allowed_providers
        usable_routed_providers = sorted(allowed_matches or routed_providers)
        disabled_reason = (
            "no_allowed_routed_provider"
            if isinstance(mapping, dict) and allowed_providers and not allowed_matches
            else None
        )
        is_specialized = _looks_like_non_chat_model(
            model_id,
            raw.get("name"),
            tags=_as_string_list(raw.get("tags")),
            description=raw.get("description"),
        )
        if is_specialized:
            disabled_reason = "not_chat_model"
        return ProviderModelRecord(
            provider=self.provider,
            model_id=model_id,
            display_name=raw.get("name"),
            capabilities=set() if is_specialized else set(OPENAI_COMPATIBLE_CAPABILITIES),
            context_window=raw.get("context_window"),
            free_status=FreeStatus.ACCOUNT_QUOTA_FREE,
            free_reason=(
                "Hugging Face routed Inference Providers use account credits "
                f"({source}; providers={','.join(usable_routed_providers)})"
            ),
            source=source,
            last_seen_at=time.time(),
            disabled_reason=disabled_reason,
            provider_metadata={
                "routed_providers": usable_routed_providers,
                "allowlist": sorted(allowed_providers),
            },
        )


class VercelAIGatewayAdapter(ProviderAdapter):
    provider = "vercel_ai_gateway"

    async def list_models(self) -> list[dict[str, Any]]:
        url = settings.VERCEL_AI_GATEWAY_BASE_URL.rstrip("/") + "/models"
        timeout = httpx.Timeout(connect=10, read=30, write=10, pool=10)
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.get(
                url,
                headers={"Content-Type": "application/json"},
            )
            response.raise_for_status()
        data = response.json()
        if isinstance(data, dict):
            models = data.get("data") or data.get("models") or []
            return models if isinstance(models, list) else []
        return data if isinstance(data, list) else []

    def normalize(self, raw: dict[str, Any]) -> ProviderModelRecord:
        model_id = str(raw.get("id") or raw.get("modelId") or raw.get("name") or "")
        tags = _as_string_list(raw.get("tags"))
        normalized_tags = {_normalized_capability_name(tag) for tag in tags}
        raw_type = str(raw.get("type") or "language").lower()
        is_specialized = _looks_like_non_chat_model(
            model_id,
            raw.get("name"),
            tags=tags,
            description=raw.get("description"),
        )
        is_language = raw_type == "language" and not is_specialized
        pricing = raw.get("pricing") if isinstance(raw.get("pricing"), dict) else {}

        capabilities = set(OPENAI_COMPATIBLE_CAPABILITIES) if is_language else set()
        input_modalities = {"text"} if is_language else set()
        output_modalities = (
            {"text"}
            if is_language
            else {"image"}
            if "image_generation" in normalized_tags or raw_type == "image"
            else set()
        )
        if is_language and {"tool_use", "tool_calling", "tools"} & normalized_tags:
            capabilities.add("tool_calling")
        if is_language and "vision" in normalized_tags:
            capabilities.add("vision_input")
            input_modalities.add("image")

        return ProviderModelRecord(
            provider=self.provider,
            model_id=model_id,
            display_name=raw.get("name"),
            capabilities=capabilities,
            context_window=_first_int(raw.get("context_window"), raw.get("context_length")),
            free_status=(
                FreeStatus.ACCOUNT_QUOTA_FREE if is_language else FreeStatus.UNKNOWN
            ),
            free_reason=(
                "Vercel AI Gateway catalog model requires certification before free routing"
                if is_language
                else "not a Vercel AI Gateway chat model"
            ),
            source="api",
            last_seen_at=time.time(),
            disabled_reason=None
            if is_language
            else "not_chat_model"
            if is_specialized
            else "not_language_model",
            input_modalities=input_modalities or {"text"},
            output_modalities=output_modalities or {"text"},
            max_output_tokens=_first_int(raw.get("max_tokens"), raw.get("max_output_tokens")),
            supports_tools="tool_calling" in capabilities,
            provider_metadata={
                "type": raw.get("type"),
                "tags": tags,
                "pricing": pricing,
            },
        )


class LLM7Adapter(ProviderAdapter):
    provider = "llm7"

    async def list_models(self) -> list[dict[str, Any]]:
        url = settings.LLM7_BASE_URL.rstrip("/") + "/models"
        timeout = httpx.Timeout(connect=10, read=30, write=10, pool=10)
        data = await _get_json_with_catalog_credentials(
            self.provider,
            url,
            timeout=timeout,
            headers={"Content-Type": "application/json"},
        )
        if isinstance(data, dict):
            models = data.get("data") or data.get("models") or []
            return models if isinstance(models, list) else []
        return data if isinstance(data, list) else []

    @staticmethod
    def _modalities(raw: dict[str, Any], direction: str) -> set[str]:
        modalities = raw.get("modalities") if isinstance(raw.get("modalities"), dict) else {}
        value = raw.get(f"{direction}_modalities") or modalities.get(direction)
        if isinstance(value, dict):
            value = value.get(direction) or value.get("input") or value.get("output")
        return set(_as_string_list(value) or ["text"])

    @staticmethod
    def _is_pro_record(model_id: str, raw: dict[str, Any] | None = None) -> bool:
        tier = str((raw or {}).get("tier") or "").strip().lower()
        return tier == "pro" or model_id.strip().lower() == "pro"

    @classmethod
    def _free_status(
        cls, model_id: str, raw: dict[str, Any] | None = None
    ) -> tuple[FreeStatus, str]:
        if cls._is_pro_record(model_id, raw):
            return (
                FreeStatus.UNKNOWN,
                "LLM7 pro tier is not treated as free/account-quota capacity by default",
            )
        return (
            FreeStatus.ACCOUNT_QUOTA_FREE,
            "LLM7 default/fast and non-pro models use account quota based capacity",
        )

    def normalize(self, raw: dict[str, Any]) -> ProviderModelRecord:
        model_id = str(raw.get("id") or raw.get("modelId") or raw.get("name") or "")
        owned_by = str(raw.get("owned_by") or "").strip()
        display_name = raw.get("display_name") or raw.get("name")
        if not display_name:
            display_name = f"{owned_by}/{model_id}" if owned_by else model_id

        input_modalities = self._modalities(raw, "input")
        output_modalities = self._modalities(raw, "output")
        context_window = (
            raw.get("context_window") if isinstance(raw.get("context_window"), dict) else {}
        )
        capabilities = set(OPENAI_COMPATIBLE_CAPABILITIES)
        if "image" in input_modalities:
            capabilities.add("vision_input")
        free_status, free_reason = self._free_status(model_id, raw)

        return ProviderModelRecord(
            provider=self.provider,
            model_id=model_id,
            display_name=str(display_name) if display_name else None,
            capabilities=capabilities,
            context_window=_first_int(
                context_window.get("tokens"),
                raw.get("context_length"),
                raw.get("context_window"),
                context_window.get("chars"),
            ),
            free_status=free_status,
            free_reason=free_reason,
            source="api",
            last_seen_at=time.time(),
            input_modalities=input_modalities,
            output_modalities=output_modalities,
            native_response_formats=set(),
            supports_tools=False,
            provider_metadata={
                "owned_by": raw.get("owned_by"),
                "tier": raw.get("tier"),
                "tools_calling": raw.get("tools_calling"),
                "modalities": raw.get("modalities"),
                "context_window": context_window,
            },
        )

    async def records(self) -> list[ProviderModelRecord]:
        records: list[ProviderModelRecord] = []
        seen: set[str] = set()
        try:
            for raw in await self.list_models():
                record = self.normalize(raw)
                if not record.model_id or record.model_id in seen:
                    continue
                records.append(record)
                seen.add(record.model_id)
        except Exception:
            return []
        return records


class KilocodeAdapter(ProviderAdapter):
    provider = "kilocode"

    async def list_models(self) -> list[dict[str, Any]]:
        url = settings.KILOCODE_BASE_URL.rstrip("/") + "/models"
        timeout = httpx.Timeout(connect=10, read=30, write=10, pool=10)
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.get(
                url,
                headers={"Content-Type": "application/json"},
            )
            response.raise_for_status()
        data = response.json()
        if isinstance(data, dict):
            models = data.get("data") or data.get("models") or []
            return models if isinstance(models, list) else []
        return data if isinstance(data, list) else []

    def normalize(self, raw: dict[str, Any]) -> ProviderModelRecord:
        model_id = str(raw.get("id") or raw.get("modelId") or raw.get("name") or "")
        pricing = raw.get("pricing") if isinstance(raw.get("pricing"), dict) else {}
        architecture = raw.get("architecture") if isinstance(raw.get("architecture"), dict) else {}
        top_provider = raw.get("top_provider") if isinstance(raw.get("top_provider"), dict) else {}
        supported_parameters = {
            _normalized_capability_name(parameter)
            for parameter in _as_string_list(raw.get("supported_parameters"))
        }

        capabilities = set(OPENAI_COMPATIBLE_CAPABILITIES)
        if supported_parameters & {"tools", "tool_choice", "function_calling"}:
            capabilities.add("tool_calling")

        input_modalities = set(
            _as_string_list(architecture.get("input_modalities") or raw.get("input_modalities"))
            or ["text"]
        )
        output_modalities = set(
            _as_string_list(architecture.get("output_modalities") or raw.get("output_modalities"))
            or ["text"]
        )

        return ProviderModelRecord(
            provider=self.provider,
            model_id=model_id,
            display_name=raw.get("name") or "Kilo Auto Free",
            capabilities=capabilities,
            context_window=_first_int(
                raw.get("context_length"), top_provider.get("context_length")
            ),
            free_status=FreeStatus.EXPLICIT_FREE,
            free_reason="Kilo Auto Free is the fixed zero-cost routed model",
            source="api",
            last_seen_at=time.time(),
            input_modalities=input_modalities,
            output_modalities=output_modalities,
            native_response_formats=set(),
            max_output_tokens=_first_int(
                top_provider.get("max_completion_tokens"),
                top_provider.get("max_output_tokens"),
                raw.get("max_completion_tokens"),
                raw.get("max_output_tokens"),
            ),
            supports_tools="tool_calling" in capabilities,
            provider_metadata={
                "description": raw.get("description"),
                "pricing": pricing,
                "architecture": architecture,
                "top_provider": top_provider,
                "supported_parameters": sorted(supported_parameters),
                "data_handling": KILOCODE_DATA_HANDLING_WARNING,
            },
        )

    async def records(self) -> list[ProviderModelRecord]:
        try:
            records = [
                self.normalize(raw)
                for raw in await self.list_models()
                if str(raw.get("id") or raw.get("modelId") or raw.get("name") or "")
                == KILOCODE_MODEL_ID
            ]
        except Exception:
            records = []
        return records


class ZAIAdapter(ProviderAdapter):
    provider = "zai"

    async def list_models(self) -> list[dict[str, Any]]:
        url = settings.ZAI_BASE_URL.rstrip("/") + "/models"
        timeout = httpx.Timeout(connect=10, read=30, write=10, pool=10)
        data = await _get_json_with_catalog_credentials(
            self.provider,
            url,
            timeout=timeout,
            headers={"Content-Type": "application/json"},
        )
        if isinstance(data, dict):
            models = data.get("data") or data.get("models") or []
            return models if isinstance(models, list) else []
        return data if isinstance(data, list) else []

    def normalize(self, raw: dict[str, Any]) -> ProviderModelRecord:
        model_id = str(raw.get("id") or raw.get("modelId") or raw.get("name") or "")
        metadata = ZAI_FREE_MODEL_METADATA.get(model_id, {})
        native_response_formats = _response_formats(raw)
        if metadata:
            native_response_formats.add("json_object")
        capabilities = set(OPENAI_COMPATIBLE_CAPABILITIES)
        capabilities.update(native_response_formats)
        capability_values = _capability_values(raw)
        supports_tools = bool(
            metadata
            or capability_values & {"tools", "tool_calling", "function_calling"}
            or _bool_capability(raw, "tools", "tool_calling", "function_calling")
        )
        if supports_tools:
            capabilities.add("tool_calling")
        free_status = FreeStatus.ACCOUNT_QUOTA_FREE
        free_reason = "Z AI catalog model requires certification before free routing"
        supports_streaming = bool(
            raw.get(
                "supports_streaming",
                raw.get("streaming", bool(metadata)),
            )
        )
        return ProviderModelRecord(
            provider=self.provider,
            model_id=model_id,
            display_name=raw.get("name") or metadata.get("display_name") or model_id,
            capabilities=capabilities,
            context_window=_first_int(raw.get("context_window"), metadata.get("context_window")),
            free_status=free_status,
            free_reason=free_reason,
            source="api",
            last_seen_at=time.time(),
            disabled_reason=None,
            input_modalities={"text"},
            output_modalities={"text"},
            native_response_formats=native_response_formats,
            max_output_tokens=_first_int(
                raw.get("max_output_tokens"),
                raw.get("max_completion_tokens"),
                metadata.get("max_output_tokens"),
            ),
            supports_streaming=supports_streaming,
            supports_tools=supports_tools,
            provider_metadata={
                "known_free_metadata": sorted(ZAI_FREE_MODEL_METADATA),
                "raw": {key: value for key, value in raw.items() if key != "id"},
            },
        )

    async def records(self) -> list[ProviderModelRecord]:
        try:
            records = [
                self.normalize(raw)
                for raw in await self.list_models()
                if str(raw.get("id") or raw.get("modelId") or raw.get("name") or "")
            ]
        except Exception:
            records = []
        return records


class OllamaCloudAdapter(ProviderAdapter):
    provider = "ollama_cloud"

    async def list_models(self) -> list[dict[str, Any]]:
        url = settings.OLLAMA_CLOUD_BASE_URL.rstrip("/") + "/tags"
        timeout = httpx.Timeout(connect=10, read=30, write=10, pool=10)
        data = await _get_json_with_catalog_credentials(
            self.provider,
            url,
            timeout=timeout,
            headers={"Content-Type": "application/json"},
        )
        if isinstance(data, dict):
            models = data.get("models") or data.get("data") or []
            return models if isinstance(models, list) else []
        return data if isinstance(data, list) else []

    def normalize(self, raw: dict[str, Any]) -> ProviderModelRecord:
        model_id = str(raw.get("name") or raw.get("model") or raw.get("id") or "")
        details = raw.get("details") if isinstance(raw.get("details"), dict) else {}
        return ProviderModelRecord(
            provider=self.provider,
            model_id=model_id,
            display_name=raw.get("name") or raw.get("model") or model_id,
            capabilities={"text", "json_prompt"},
            context_window=_first_int(raw.get("context_window"), raw.get("context_length")),
            free_status=FreeStatus.ACCOUNT_QUOTA_FREE,
            free_reason="Ollama Cloud use is account quota based",
            source="api",
            last_seen_at=time.time(),
            provider_metadata={
                "details": details,
                "digest": raw.get("digest"),
                "modified_at": raw.get("modified_at"),
                "size": raw.get("size"),
            },
        )


def configured_adapters() -> list[ProviderAdapter]:
    adapters: list[ProviderAdapter] = []
    if settings.ai_provider_enabled("openrouter") and _catalog_credentials("openrouter"):
        adapters.append(OpenRouterAdapter())
    if settings.ai_provider_enabled("nvidia") and _catalog_credentials("nvidia"):
        adapters.append(NvidiaAdapter())
    if settings.ai_provider_enabled("groq") and _catalog_credentials("groq"):
        adapters.append(GroqAdapter())
    if settings.ai_provider_enabled("gemini") and _catalog_credentials("gemini"):
        adapters.append(GeminiAdapter())
    if settings.ai_provider_enabled("cloudflare") and _catalog_credentials("cloudflare"):
        adapters.append(CloudflareAdapter())
    if settings.ai_provider_enabled("mistral") and _catalog_credentials("mistral"):
        adapters.append(MistralAdapter())
    if settings.ai_provider_enabled("cerebras") and _catalog_credentials("cerebras"):
        adapters.append(CerebrasAdapter())
    if settings.ai_provider_enabled("opencodezen") and _catalog_credentials("opencodezen"):
        adapters.append(OpenCodeZenAdapter())
    if settings.ai_provider_enabled("cohere") and _catalog_credentials("cohere"):
        adapters.append(CohereAdapter())
    if settings.ai_provider_enabled("github_models") and _catalog_credentials("github_models"):
        adapters.append(GitHubModelsAdapter())
    if settings.ai_provider_enabled("huggingface") and _catalog_credentials("huggingface"):
        adapters.append(HuggingFaceAdapter())
    if settings.ai_provider_enabled("vercel_ai_gateway") and _catalog_credentials("vercel_ai_gateway"):
        adapters.append(VercelAIGatewayAdapter())
    if settings.ai_provider_enabled("zai") and _catalog_credentials("zai"):
        adapters.append(ZAIAdapter())
    if settings.ai_provider_enabled("llm7") and _catalog_credentials("llm7"):
        adapters.append(LLM7Adapter())
    if settings.ai_provider_enabled("kilocode") and _catalog_credentials("kilocode"):
        adapters.append(KilocodeAdapter())
    if settings.ai_provider_enabled("ollama_cloud") and _catalog_credentials("ollama_cloud"):
        adapters.append(OllamaCloudAdapter())
    return adapters
