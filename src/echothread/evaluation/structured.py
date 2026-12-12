"""Deterministic evaluation of the JSON Schema subset used in LLM benchmarks."""

import json
import math
from dataclasses import dataclass

_TYPES = {
    "object": (dict,),
    "array": (list,),
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "null": (type(None),),
}


def _reject_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON number: {value}.")


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("JSON number exceeds the supported finite range.")
    return number


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key!r}.")
        result[key] = value
    return result


def parse_json(text: str) -> object:
    """Parse strict JSON, rejecting duplicate keys and non-finite numbers."""
    return json.loads(
        text, object_pairs_hook=_unique_object, parse_constant=_reject_constant,
        parse_float=_finite_float,
    )


def check_schema(schema: dict) -> None:
    """Reject unsupported schema keywords before using a benchmark dataset."""
    if not isinstance(schema, dict):
        raise ValueError("Expected a JSON schema object.")
    kind = schema.get("type")
    if not isinstance(kind, str) or kind not in _TYPES:
        raise ValueError("Schema requires one supported type.")
    allowed = {"type", "enum"}
    if kind == "object":
        allowed.update(("properties", "required", "additionalProperties"))
        properties = schema.get("properties", {})
        required = schema.get("required", [])
        if not isinstance(properties, dict) or not isinstance(required, list):
            raise ValueError("Object schema requires a properties object and a required array.")
        if not all(isinstance(key, str) and key in properties for key in required):
            raise ValueError("Each required field must appear in properties.")
        if type(schema.get("additionalProperties", True)) is not bool:
            raise ValueError("additionalProperties must be a boolean.")
        for child in properties.values():
            check_schema(child)
    elif kind == "array":
        allowed.add("items")
        check_schema(schema.get("items"))
    if extra := schema.keys() - allowed:
        raise ValueError(f"Unsupported schema keywords: {', '.join(sorted(extra))}.")
    if "enum" in schema and (not isinstance(schema["enum"], list) or not schema["enum"]):
        raise ValueError("Schema enum must be a nonempty array.")


def _equal(left: object, right: object) -> bool:
    if type(left) in (int, float) and type(right) in (int, float):
        return left == right
    if type(left) is not type(right):
        return False
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_equal(left[key], right[key]) for key in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_equal(a, b) for a, b in zip(left, right))
    return left == right


def _schema_error(value: object, schema: dict, path: str = "$") -> str | None:
    kind = schema["type"]
    integral_number = kind == "integer" and type(value) is float and value.is_integer()
    if type(value) not in _TYPES[kind] and not integral_number:
        return f"{path}: expected {kind}."
    if "enum" in schema and not any(_equal(value, option) for option in schema["enum"]):
        return f"{path}: value is outside the allowed enum."
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in value:
                return f"{path}: missing required field {key!r}."
        for key, item in value.items():
            if key in properties:
                if error := _schema_error(item, properties[key], f"{path}.{key}"):
                    return error
            elif schema.get("additionalProperties") is False:
                return f"{path}: unexpected field {key!r}."
    elif isinstance(value, list):
        for index, item in enumerate(value):
            if error := _schema_error(item, schema["items"], f"{path}[{index}]"):
                return error
    return None


def validate_json_schema(value: object, schema: dict) -> str | None:
    """Return the first schema violation, or None for a valid value."""
    check_schema(schema)
    return _schema_error(value, schema)


@dataclass(frozen=True, slots=True)
class Evaluation:
    manual_review: bool
    json_valid: bool | None = None
    schema_valid: bool | None = None
    objective_correct: bool | None = None
    mismatched_fields: tuple[str, ...] = ()
    error: str | None = None


def evaluate_response(
    text: str, schema: dict | None, expected: dict | None
) -> Evaluation:
    """Score explicit top-level expected fields without judging free-form responses."""
    if schema is None and expected is None:
        return Evaluation(manual_review=True)
    try:
        result = parse_json(text)
    except (ValueError, RecursionError) as exc:
        return Evaluation(
            False, False, False if schema is not None else None,
            False if expected is not None else None, error=str(exc),
        )
    error = validate_json_schema(result, schema) if schema is not None else None
    mismatched = tuple(
        key for key, value in (expected or {}).items()
        if not isinstance(result, dict) or key not in result or not _equal(result[key], value)
    )
    return Evaluation(
        False, True, error is None if schema is not None else None,
        not error and not mismatched if expected is not None else None,
        mismatched, error,
    )
