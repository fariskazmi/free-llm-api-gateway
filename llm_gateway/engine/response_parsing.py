"""Response parsing helpers for AI provider outputs."""

import json
import re
from typing import Any

from pydantic import ValidationError

MAX_VALIDATION_LOG_INPUT_CHARS = 500
MAX_VALIDATION_LOG_COLLECTION_ITEMS = 20
MAX_VALIDATION_LOG_DEPTH = 6
SCHEMA_KEYS = {
    "$defs",
    "anyOf",
    "default",
    "description",
    "enum",
    "items",
    "maximum",
    "minimum",
    "properties",
    "required",
    "title",
    "type",
}


class OutputValidationError(Exception):
    """Raised when a provider answered but the output did not validate."""


def _is_schema_fragment(text: str) -> bool:
    """Detect if extracted text is a schema definition rather than actual data."""
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            properties = obj.get("properties")
            if isinstance(properties, dict) and properties:
                property_values = list(properties.values())
                if all(_looks_like_schema_property(value) for value in property_values):
                    return True
            if obj and all(_looks_like_schema_property(value) for value in obj.values()):
                return True
            if "type" in obj or "description" in obj:
                schema_keys = SCHEMA_KEYS
                if len(obj) <= 4 and sum(1 for key in obj if key in schema_keys) >= len(obj) / 2:
                    return True
        if isinstance(obj, list) and obj:
            return all(_looks_like_schema_property(value) for value in obj) or _looks_like_required_field_list(obj)
    except (json.JSONDecodeError, ValueError):
        schema_key_count = sum(
            1 for key in SCHEMA_KEYS if re.search(rf'"{re.escape(key)}"\s*:', text)
        )
        has_schema_type = re.search(
            r'"type"\s*:\s*"(?:array|boolean|integer|null|number|object|string)"',
            text,
        )
        return bool(has_schema_type and schema_key_count >= 2)
    return False


def _looks_like_schema_property(value: Any) -> bool:
    if not isinstance(value, dict) or not value:
        return False
    schema_key_count = sum(1 for key in value if key in SCHEMA_KEYS)
    return schema_key_count >= max(1, len(value) / 2)


def _looks_like_required_field_list(value: Any) -> bool:
    if not isinstance(value, list) or len(value) < 2:
        return False
    return all(
        isinstance(item, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", item.strip())
        for item in value
    )


def _properties_wrapper_payload(text: str) -> str | None:
    try:
        obj = json.loads(text)
        if not isinstance(obj, dict):
            return None
        properties = obj.get("properties")
        if not isinstance(properties, dict) or not properties:
            return None
        if not ({"required", "title", "type"} & obj.keys()):
            return None
        if all(_looks_like_schema_property(value) for value in properties.values()):
            return None
        return json.dumps(properties)
    except (json.JSONDecodeError, ValueError, TypeError):
        return None


def _payload_or_unwrapped_properties(payload: str) -> str | None:
    unwrapped = _properties_wrapper_payload(payload)
    if unwrapped and not _is_schema_fragment(unwrapped):
        return unwrapped
    if not _is_schema_fragment(payload):
        return payload
    return None


_UNQUOTED_KEY_RE = re.compile(r"(\{|,)\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*:")
_STRAY_LETTER_BEFORE_NUMBER_RE = re.compile(r":\s*[a-zA-Z]\s+([\d.]+)(?=[,}])")


def _apply_outside_strings(text: str, transform) -> str:
    """Apply ``transform`` only to spans of ``text`` that fall OUTSIDE JSON string
    literals, leaving the contents of string values byte-for-byte intact.

    The unquoted-key repair must not fire on a ``, word:`` sequence that merely
    appears inside a string value (e.g. a reasoning of "Looks good, summary: ..."),
    which would inject a stray quote and turn recoverable JSON into garbage."""
    result: list[str] = []
    segment: list[str] = []
    in_string = False
    escaped = False
    for char in text:
        if in_string:
            result.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            result.append(transform("".join(segment)))
            segment = []
            result.append(char)
            in_string = True
            continue
        segment.append(char)
    result.append(transform("".join(segment)))
    return "".join(result)


def _clean_malformed_json(text: str) -> str:
    """Attempt to clean up common malformations in LLM-generated JSON."""
    # The stray-quote escape must see RAW text: the '"' it rewrites is a broken
    # string BOUNDARY, which _apply_outside_strings consumes as a delimiter (and
    # it cannot match inside valid strings — escaped quotes fail the lookbehind).
    text = re.sub(r'(?<=\d)"(?=(?:\s+[A-Za-z]|\)|\.|/))', r'\\"', text)

    # Strip stray letters before numeric values and quote unquoted object keys,
    # but only at structural positions (outside string literals) so a ': M 40,'
    # or ', word:' inside a string value is never mangled.
    def _structural_repairs(segment: str) -> str:
        segment = _STRAY_LETTER_BEFORE_NUMBER_RE.sub(r": \1", segment)
        return _UNQUOTED_KEY_RE.sub(r'\1 "\2":', segment)

    return _apply_outside_strings(text, _structural_repairs)


def _balanced_json_end(text: str, start: int) -> int | None:
    stack: list[str] = [text[start]]
    in_string = False
    escaped = False
    for index in range(start + 1, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
            continue
        if char in "{[":
            stack.append(char)
            continue
        if char not in "}]":
            continue
        opener = stack[-1]
        if (opener, char) not in {("{", "}"), ("[", "]")}:
            return None
        stack.pop()
        if not stack:
            return index
    return None


def _balanced_json_payloads(text: str) -> list[str]:
    payloads: list[str] = []
    index = 0
    while index < len(text):
        if text[index] not in "{[":
            index += 1
            continue
        end = _balanced_json_end(text, index)
        if end is None:
            index += 1
            continue
        payloads.append(text[index : end + 1])
        index = end + 1
    return payloads


def _repair_truncated_json_payload(text: str) -> str | None:
    stripped = text.strip()
    if not stripped or stripped[0] not in "{[":
        return None

    stack: list[str] = []
    # Per open container: position just after its opener and position of the last
    # structural comma inside it, so a payload cut off MID-STRING can drop the
    # dangling partial member back to the last complete element.
    member_starts: list[int] = []
    last_commas: list[int | None] = []
    in_string = False
    escaped = False
    for index, char in enumerate(stripped):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
            continue
        if char in "{[":
            stack.append(char)
            member_starts.append(index + 1)
            last_commas.append(None)
            continue
        if char == ",":
            if last_commas:
                last_commas[-1] = index
            continue
        if char not in "}]":
            continue
        if not stack:
            return None
        opener = stack.pop()
        member_starts.pop()
        last_commas.pop()
        if (opener, char) not in {("{", "}"), ("[", "]")}:
            return None

    if not stack:
        return None

    if in_string:
        # Cut mid-string (the common token-limit truncation shape): drop the
        # dangling partial key/value entirely. Never close the quote around the
        # partial content — that would validate truncated text (a cut-off URL,
        # price, ...) as a complete value.
        last_comma = last_commas[-1]
        cut = last_comma if last_comma is not None else member_starts[-1]
        candidate = stripped[:cut].rstrip()
    else:
        candidate = stripped.rstrip()
    if candidate.endswith(","):
        candidate = candidate[:-1].rstrip()
    closers = "".join("}" if opener == "{" else "]" for opener in reversed(stack))
    repaired = f"{candidate}{closers}"
    try:
        json.loads(repaired)
    except (json.JSONDecodeError, TypeError, ValueError):
        return None
    return repaired


def _extract_json_payload(text: str, *, logger: Any | None = None) -> str:
    """Extract JSON payload from LLM response with robustness against common malformations."""
    stripped = text.strip()
    diagnostic_info = {
        "original_length": len(stripped),
        "extraction_steps": [],
    }

    if stripped and stripped[0] in "{[":
        root_end = _balanced_json_end(stripped, 0)
        if root_end is None:
            diagnostic_info["extraction_steps"].append("truncated_root_payload")
            return stripped
        # A COMPLETE balanced root (with or without trailing prose) must win over
        # the fence regex below, which has no in-string protection and would
        # hijack ``` pairs embedded inside string values as the payload. Genuine
        # schema-echo roots still fall through to the fence/salvage paths.
        extracted = _payload_or_unwrapped_properties(stripped[: root_end + 1])
        if extracted is not None:
            diagnostic_info["extraction_steps"].append("balanced_root_payload")
            return extracted
        diagnostic_info["extraction_steps"].append("root_was_schema_fragment")

    fenced_match = re.search(r"```(?:json)?\s*(.*?)```", stripped, flags=re.IGNORECASE | re.DOTALL)
    if fenced_match:
        payload = fenced_match.group(1).strip()
        diagnostic_info["extraction_steps"].append("fenced_code_block")
        extracted = _payload_or_unwrapped_properties(payload)
        if extracted is not None:
            return extracted
        diagnostic_info["extraction_steps"].append("fenced_was_schema_fragment")

    fallback_array_payload: str | None = None
    for payload in _balanced_json_payloads(stripped):
        diagnostic_info["extraction_steps"].append("balanced_payload")
        extracted = _payload_or_unwrapped_properties(payload)
        if extracted is not None:
            if extracted != payload:
                diagnostic_info["extraction_steps"].append("properties_wrapper_unwrapped")
            if extracted.lstrip().startswith("{"):
                return extracted
            if fallback_array_payload is None:
                fallback_array_payload = extracted
                diagnostic_info["extraction_steps"].append("balanced_array_deferred")
            continue
        diagnostic_info["extraction_steps"].append("balanced_was_schema_fragment")

    object_start = stripped.find("{")
    object_end = stripped.rfind("}")
    if object_start != -1 and object_end > object_start:
        payload = stripped[object_start : object_end + 1]
        diagnostic_info["extraction_steps"].append("object_extraction")
        extracted = _payload_or_unwrapped_properties(payload)
        if extracted is not None:
            return extracted
        diagnostic_info["extraction_steps"].append("object_was_schema_fragment")

    array_start = stripped.find("[")
    array_end = stripped.rfind("]")
    if array_start != -1 and array_end > array_start:
        payload = stripped[array_start : array_end + 1]
        diagnostic_info["extraction_steps"].append("array_extraction")
        if not _is_schema_fragment(payload):
            return payload
        diagnostic_info["extraction_steps"].append("array_was_schema_fragment")

    cleaned = _clean_malformed_json(stripped)
    if cleaned != stripped:
        object_start = cleaned.find("{")
        object_end = cleaned.rfind("}")
        if object_start != -1 and object_end > object_start:
            payload = cleaned[object_start : object_end + 1]
            diagnostic_info["extraction_steps"].append("malformed_cleanup_object")
            extracted = _payload_or_unwrapped_properties(payload)
            if extracted is not None:
                return extracted

    if fallback_array_payload is not None:
        return fallback_array_payload

    if logger is not None:
        logger.debug(
            "json_extraction_diagnostics",
            diagnostic_steps=diagnostic_info["extraction_steps"],
            text_preview=stripped[:200],
        )

    return stripped


def _truncate_log_input(value: Any, *, depth: int = 0) -> Any:
    if not isinstance(value, str):
        if depth >= MAX_VALIDATION_LOG_DEPTH:
            return f"<{type(value).__name__} truncated>"
        if isinstance(value, dict):
            items = list(value.items())
            safe_value = {
                key: _truncate_log_input(item_value, depth=depth + 1)
                for key, item_value in items[:MAX_VALIDATION_LOG_COLLECTION_ITEMS]
            }
            if len(items) > MAX_VALIDATION_LOG_COLLECTION_ITEMS:
                safe_value["..."] = f"{len(items) - MAX_VALIDATION_LOG_COLLECTION_ITEMS} more item(s) truncated"
            return safe_value
        if isinstance(value, list):
            safe_items = [
                _truncate_log_input(item, depth=depth + 1)
                for item in value[:MAX_VALIDATION_LOG_COLLECTION_ITEMS]
            ]
            if len(value) > MAX_VALIDATION_LOG_COLLECTION_ITEMS:
                safe_items.append(
                    f"{len(value) - MAX_VALIDATION_LOG_COLLECTION_ITEMS} more item(s) truncated"
                )
            return safe_items
        if isinstance(value, tuple):
            safe_items = tuple(
                _truncate_log_input(item, depth=depth + 1)
                for item in value[:MAX_VALIDATION_LOG_COLLECTION_ITEMS]
            )
            if len(value) > MAX_VALIDATION_LOG_COLLECTION_ITEMS:
                return (*safe_items, f"{len(value) - MAX_VALIDATION_LOG_COLLECTION_ITEMS} more item(s) truncated")
            return safe_items
        return value
    if len(value) <= MAX_VALIDATION_LOG_INPUT_CHARS:
        return value
    return f"{value[:MAX_VALIDATION_LOG_INPUT_CHARS]}...[truncated]"


def _safe_validation_error_detail(error: dict[str, Any]) -> dict[str, Any]:
    safe_error = dict(error)
    if "input" in safe_error:
        safe_error["input"] = _truncate_log_input(safe_error["input"])
    return safe_error


def _schema_echo_candidate_value(
    field_name: str,
    value: Any,
    *,
    expected_description: str | None,
) -> Any:
    if isinstance(value, dict):
        if field_name == "confidence":
            for key in ("value", "score", "confidence"):
                numeric_value = value.get(key)
                if isinstance(numeric_value, int | float):
                    return float(numeric_value)
        description = value.get("description")
        if (
            isinstance(description, str)
            and description.strip()
            and description.strip() != (expected_description or "").strip()
        ):
            return description.strip()
        return None
    if isinstance(value, str) and value.strip():
        return value.strip()
    if isinstance(value, int | float | bool):
        return value
    return None


def _inline_scalar_schema_tail_candidate(
    text: str,
    response_schema_name: str,
    field_names: set[str],
) -> dict[str, Any]:
    schema_name_index = text.rfind(response_schema_name)
    if schema_name_index == -1:
        return {}

    tail = text[schema_name_index + len(response_schema_name):]
    candidate: dict[str, Any] = {}
    scalar_pattern = r'"(?:\\.|[^"\\])*"|[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?|true|false|null'

    for field_name in field_names:
        field_pattern = re.compile(
            rf'"{re.escape(field_name)}"\s*:\s*({scalar_pattern})',
            flags=re.IGNORECASE,
        )
        matches = list(field_pattern.finditer(tail))
        if not matches:
            continue
        raw_value = matches[-1].group(1)
        try:
            candidate[field_name] = json.loads(raw_value)
        except (json.JSONDecodeError, TypeError, ValueError):
            continue

    return candidate


def _schema_echo_fallback_result(text: str, response_schema: type, *, logger: Any) -> object | None:
    if not hasattr(response_schema, "model_json_schema") or not hasattr(response_schema, "model_validate"):
        return None

    schema = response_schema.model_json_schema()
    expected_properties = schema.get("properties")
    if not isinstance(expected_properties, dict) or not expected_properties:
        return None
    field_names = set(expected_properties)

    for payload in _balanced_json_payloads(text):
        try:
            obj = json.loads(payload)
        except (json.JSONDecodeError, TypeError, ValueError):
            continue
        if not isinstance(obj, dict):
            continue

        candidate: dict[str, Any] = {}
        for container in (obj.get("properties"), obj):
            if not isinstance(container, dict):
                continue
            for field_name in field_names:
                if field_name in candidate or field_name not in container:
                    continue
                field_schema = expected_properties.get(field_name)
                expected_description = (
                    field_schema.get("description")
                    if isinstance(field_schema, dict)
                    else None
                )
                value = _schema_echo_candidate_value(
                    field_name,
                    container[field_name],
                    expected_description=expected_description,
                )
                if value is not None:
                    candidate[field_name] = value

        # Do NOT fabricate a confidence value when the model omitted it. A
        # genuine schema echo (the model parroting the JSON schema instead of
        # answering) frequently lacks confidence; injecting a synthetic 0.5 here
        # would let hallucinated/echoed data validate as a medium-confidence
        # result and flow into catalog writes. Leaving it absent makes the
        # required-field ValidationError fire below and the salvage fail, which
        # is the intended outcome for a real schema echo.
        if not candidate:
            continue
        try:
            result = response_schema.model_validate(candidate)
        except ValidationError:
            continue
        logger.debug(
            "response_salvaged_from_schema_echo",
            schema=response_schema.__name__,
            fields=sorted(candidate),
        )
        return result

    candidate = _inline_scalar_schema_tail_candidate(text, response_schema.__name__, field_names)
    # As above: never synthesize a missing confidence. Let the required-field
    # ValidationError reject a schema echo that lacks a real confidence value.
    if candidate:
        try:
            result = response_schema.model_validate(candidate)
        except ValidationError:
            return None
        logger.debug(
            "response_salvaged_from_schema_echo_inline_fields",
            schema=response_schema.__name__,
            fields=sorted(candidate),
        )
        return result

    return None


def _validate_after_truncated_json_repair(
    payload: str,
    response_schema: type,
    *,
    logger: Any,
) -> object | None:
    repaired_payload = _repair_truncated_json_payload(payload)
    if repaired_payload is None:
        return None
    try:
        result = response_schema.model_validate_json(repaired_payload)
    except ValidationError:
        return None
    logger.debug(
        "response_validated_after_truncated_json_repair",
        schema=response_schema.__name__,
    )
    return result


def parse_response_with_schema(
    response: Any,
    response_schema: type | None,
    *,
    logger: Any,
) -> object:
    """Parse an AI response and validate it against an optional schema."""
    if not response_schema:
        return response.text

    parsed = getattr(response, "parsed", None)
    if parsed is not None:
        logger.debug("response_parsed_from_native_structured_output")
        return parsed

    text = getattr(response, "text", "") or ""
    payload = _extract_json_payload(text, logger=logger)

    try:
        if hasattr(response_schema, "model_validate_json"):
            try:
                result = response_schema.model_validate_json(payload)
            except ValidationError:
                cleaned_payload = _clean_malformed_json(payload)
                if cleaned_payload != payload:
                    try:
                        result = response_schema.model_validate_json(cleaned_payload)
                    except ValidationError:
                        repaired_result = _validate_after_truncated_json_repair(
                            cleaned_payload,
                            response_schema,
                            logger=logger,
                        )
                        if repaired_result is not None:
                            return repaired_result
                        raise
                    logger.debug(
                        "response_validated_after_json_cleanup",
                        schema=response_schema.__name__,
                    )
                    return result
                repaired_result = _validate_after_truncated_json_repair(
                    payload,
                    response_schema,
                    logger=logger,
                )
                if repaired_result is not None:
                    return repaired_result
                salvaged_result = _schema_echo_fallback_result(text, response_schema, logger=logger)
                if salvaged_result is not None:
                    return salvaged_result
                raise
            logger.debug("response_validated_successfully", schema=response_schema.__name__)
            return result
        try:
            result = json.loads(payload)
        except json.JSONDecodeError:
            cleaned_payload = _clean_malformed_json(payload)
            if cleaned_payload == payload:
                raise
            result = json.loads(cleaned_payload)
            logger.debug(
                "response_json_cleanup_success",
                schema=response_schema.__name__,
            )
            return result
        logger.debug("response_parsed_as_json", schema=response_schema.__name__)
        return result
    except ValidationError as exc:
        logger.debug(
            "response_validation_error",
            schema=response_schema.__name__,
            error_count=len(exc.errors()),
            first_error=_safe_validation_error_detail(exc.errors()[0]) if exc.errors() else None,
            payload_preview=payload[:500],
        )
        detail = exc.errors()[0] if exc.errors() else exc
        raise OutputValidationError(
            f"Validation failed for {response_schema.__name__}: {detail}"
        ) from exc
    except json.JSONDecodeError as exc:
        logger.debug(
            "response_json_decode_error",
            schema=response_schema.__name__,
            error=str(exc),
            payload_preview=payload[:500],
        )
        raise OutputValidationError(f"Failed to decode JSON: {exc}") from exc
    except Exception:
        logger.debug(
            "response_parse_unexpected_error",
            schema=response_schema.__name__,
            payload_preview=payload[:500],
        )
        raise
