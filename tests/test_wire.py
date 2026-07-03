import pytest
from pydantic import BaseModel, ValidationError, field_validator

from llm_gateway.wire import GenerateRequest, WireSchemaShim


class Item(BaseModel):
    name: str
    confidence: float

    @field_validator("name")
    @classmethod
    def _nonempty(cls, v):
        if not v:
            raise ValueError("empty name")
        return v


def test_shim_quacks_like_a_pydantic_class():
    shim = WireSchemaShim.from_schema(Item)
    assert shim.__name__ == "Item"
    assert shim.model_json_schema() == Item.model_json_schema()
    assert hasattr(shim, "model_validate_json")


def test_shim_accepts_parseable_json_with_required_keys():
    shim = WireSchemaShim.from_schema(Item)
    out = shim.model_validate_json('{"name": "AGV K6", "confidence": 0.9}')
    assert out == {"name": "AGV K6", "confidence": 0.9}


def test_shim_raises_real_pydantic_validation_error_on_missing_required_key():
    """Must be a genuine pydantic.ValidationError — the engine's salvage ladder
    catches exactly that type (response_parsing.py:582/587)."""
    shim = WireSchemaShim.from_schema(Item)
    with pytest.raises(ValidationError):
        shim.model_validate_json('{"name": "AGV K6"}')  # confidence missing
    with pytest.raises(ValidationError):
        shim.model_validate_json("not json at all")


def test_shim_is_lax_about_types_like_pydantic_lax_mode():
    """Type-level checks are deferred to client-side hydration: '0.9' as a string
    must NOT fail the shim (pydantic would coerce it), only missing keys fail."""
    shim = WireSchemaShim.from_schema(Item)
    out = shim.model_validate_json('{"name": "x", "confidence": "0.9"}')
    assert out["confidence"] == "0.9"


def test_generate_request_round_trips_a_schema():
    req = GenerateRequest.for_schema(
        contents="hi", response_schema=Item, feature_name="f",
    )
    assert req.schema_name == "Item"
    assert req.json_schema == Item.model_json_schema()
    assert GenerateRequest.model_validate_json(req.model_dump_json()) == req
