import pytest

from echothread.evaluation.structured import check_schema, evaluate_response, validate_json_schema

SCHEMA = {
    "type": "object",
    "properties": {
        "intent": {"type": "string", "enum": ["billing", "refund"]},
        "quantity": {"type": "integer"},
    },
    "required": ["intent", "quantity"],
    "additionalProperties": False,
}
EXPECTED = {"intent": "billing", "quantity": 2}


@pytest.mark.parametrize(("text", "parsed", "schema_ok", "correct"), [
    ('{"quantity": 2, "intent": "billing"}', True, True, True),
    ('{"quantity": 2.0, "intent": "billing"}', True, True, True),
    ('{"quantity": 2, "intent": "refund"}', True, True, False),
    ('{"quantity": 3, "intent": "billing"}', True, True, False),
    ('{"quantity": 2, "intent": "order"}', True, False, False),
    ('{"quantity": true, "intent": "billing"}', True, False, False),
    ('{"intent": "billing"}', True, False, False),
    ('{"intent": "billing", "quantity": 2, "extra": true}', True, False, False),
    ('[2, "billing"]', True, False, False),
    ('{"quantity": 2, "quantity": 2, "intent": "billing"}', False, False, False),
    ('{"quantity": NaN, "intent": "billing"}', False, False, False),
    ('{"quantity": 1e999, "intent": "billing"}', False, False, False),
    ('```json\n{"quantity": 2, "intent": "billing"}\n```', False, False, False),
])
def test_objective_evaluation(text: str, parsed: bool, schema_ok: bool, correct: bool) -> None:
    result = evaluate_response(text, SCHEMA, EXPECTED)
    assert result.json_valid is parsed
    assert result.schema_valid is schema_ok
    assert result.objective_correct is correct
    assert not result.manual_review


def test_manual_and_unscored_structured_cases() -> None:
    assert evaluate_response("I can help.", None, None).manual_review
    result = evaluate_response('{"quantity":2,"intent":"billing"}', SCHEMA, None)
    assert result.schema_valid is True
    assert result.objective_correct is None


def test_nested_schema() -> None:
    schema = {"type": "array", "items": SCHEMA}
    assert validate_json_schema([EXPECTED], schema) is None
    assert "missing required field" in validate_json_schema([{"quantity": 2}], schema)
    with pytest.raises(ValueError, match="Unsupported schema"):
        check_schema({"type": "string", "minLength": 3})
