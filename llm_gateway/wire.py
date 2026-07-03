"""Wire contract between SDK and service. NO engine imports allowed here
(the client package must stay importable without engine dependencies)."""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, ValidationError
from pydantic_core import InitErrorDetails, PydanticCustomError


class GenerateRequest(BaseModel):
    contents: str
    schema_name: str | None = None
    json_schema: dict[str, Any] | None = None
    max_retries_per_model: int = 1
    feature_name: str | None = None
    routing_profile: str | None = None
    required_capabilities: list[str] | None = None
    preferred_capabilities: list[str] | None = None
    max_output_tokens: int | None = None
    timeout_seconds: float | None = None
    structured_output_mode: str | None = None
    system_instruction: str | None = None

    @classmethod
    def for_schema(cls, contents: str, response_schema: type | None = None, **kwargs):
        if response_schema is not None:
            kwargs["schema_name"] = response_schema.__name__
            kwargs["json_schema"] = response_schema.model_json_schema()
        return cls(contents=contents, **kwargs)


class WireGeneration(BaseModel):
    status: Literal["ok"] = "ok"
    text: str | None = None          # set when no schema was requested
    parsed: dict[str, Any] | list | None = None  # set when a schema was requested
    provider: str
    model: str
    attempt: int
    prompt_hash: str
    schema_name: str | None
    feature_name: str | None
    duration_ms: float
    routing_profile: str | None = None
    structured_output_mode: str | None = None
    fallback_rank: int | None = None
    credential_id: str | None = None
    credential_label: str | None = None


class WireError(BaseModel):
    status: Literal["error"] = "error"
    error_type: Literal[
        "AllModelsExhaustedError",
        "AIInventoryWarmingError",
        "AIConfigurationError",
        "OutputValidationError",
    ]
    message: str


def _required_key_errors(payload: Any, schema: dict[str, Any]) -> list[InitErrorDetails]:
    """Presence-only check: required keys at the top level ONLY. Nested object
    validation and type checks are intentionally SKIPPED — pydantic's lax
    coercion and full nested-schema validation happen client-side, during
    hydration; enforcing them here would reject payloads the real class would
    accept (e.g. "0.9" for a float)."""
    errors: list[InitErrorDetails] = []
    if not isinstance(payload, dict):
        return [InitErrorDetails(
            type=PydanticCustomError("dict_type", "payload is not an object"),
            loc=(), input=payload,
        )]
    for key in schema.get("required", []):
        if key not in payload:
            errors.append(InitErrorDetails(
                type=PydanticCustomError("missing", "required key absent"),
                loc=(key,), input=payload,
            ))
    return errors


class WireSchemaShim:
    """Duck-typed stand-in for a Pydantic class on the server side.

    The engine only ever touches response_schema via: __name__,
    model_json_schema(), model_validate_json(), model_validate()
    (verified inventory: response_parsing.py + facade request builders).
    Validation here = JSON-parseable + required keys present; it raises a
    REAL pydantic.ValidationError so the engine's salvage/mode-ladder
    control flow is byte-identical to the in-process path.
    """

    def __init__(self, schema_name: str, json_schema: dict[str, Any]):
        self.__name__ = schema_name
        self._json_schema = json_schema

    @classmethod
    def from_schema(cls, response_schema: type) -> "WireSchemaShim":
        return cls(response_schema.__name__, response_schema.model_json_schema())

    @classmethod
    def from_request(cls, request: GenerateRequest) -> "WireSchemaShim | None":
        if request.json_schema is None:
            return None
        return cls(request.schema_name or "WireSchema", request.json_schema)

    def model_json_schema(self) -> dict[str, Any]:
        return self._json_schema

    def _raise(self, errors: list[InitErrorDetails]):
        raise ValidationError.from_exception_data(self.__name__, errors)

    def model_validate(self, obj: Any) -> Any:
        errors = _required_key_errors(obj, self._json_schema)
        if errors:
            self._raise(errors)
        return obj

    def model_validate_json(self, data: str | bytes) -> Any:
        try:
            payload = json.loads(data)
        except json.JSONDecodeError as exc:
            self._raise([InitErrorDetails(
                type=PydanticCustomError("json_invalid", "invalid JSON: {reason}",
                                         {"reason": str(exc)}),
                loc=(), input=data,
            )])
        return self.model_validate(payload)
