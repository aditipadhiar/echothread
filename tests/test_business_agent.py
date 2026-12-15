import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from echothread.business_tools import BusinessTools, ToolError, normalize_order_id
from echothread.conversation import ConversationHistory
from echothread.llm import ChatRequest, ChatResponse, RuntimeMetrics
from echothread.orchestration.business_agent import BusinessAgent, PLAN_SCHEMA


def test_synthetic_tools() -> None:
    tools = BusinessTools()
    assert tools.get_order_status("ET-1042").value.status == "delayed"
    assert tools.get_billing_details("ET-1042").value.settled_charges_cents == (2499, 2499)
    assert tools.get_billing_details("ET-1045").value.settled_charges_cents == ()
    for number in (1042, 1043, 1044, 1045, 1046, 1047):
        assert tools.check_refund_eligibility(f"ET-{number}").value.eligible == (number in (1042, 1043))
    for tool in (tools.get_order_status, tools.check_refund_eligibility, tools.get_billing_details):
        assert not tool("ET-9999").found
        with pytest.raises(ToolError):
            tool("81042")


@pytest.mark.parametrize("raw", ["ET-1042", " et 1042 ", "E T - 1 0 4 2", "Et1042"])
def test_normalization(raw: str) -> None:
    assert normalize_order_id(raw) == "ET-1042"


@pytest.mark.parametrize("raw", ["81042", "1042", "AT-1042", "ET-10422", "ET-1042.5", "ET-1042 5"])
def test_no_guessing(raw: str) -> None:
    with pytest.raises(ToolError):
        normalize_order_id(raw)


def completion(payload: object) -> ChatResponse:
    return ChatResponse("fake", json.dumps(payload), True, "stop", 0, None, 0.2, 1, RuntimeMetrics())


def call(name: str, order_id: str = "ET-1042") -> dict:
    return {"name": name, "arguments": {"order_id": order_id}}


def request(history: ConversationHistory, user: str) -> ChatRequest:
    return ChatRequest("local", history.messages("Support", user))


@pytest.mark.parametrize("calls", [
    [call("issue_refund")],
    [{"name": "get_order_status", "arguments": {"order_id": "ET-1042", "extra": 1}}],
    [{"name": "get_order_status", "arguments": {"order_id": 81042}}],
    [call("get_order_status", "ET-1043")],
    [call("get_order_status"), call("get_order_status")],
    [call("get_order_status"), call("get_billing_details"), call("check_refund_eligibility"), call("get_order_status")],
])
def test_rejected_plan_executes_nothing(calls: list) -> None:
    tools = Mock(spec=BusinessTools)
    tools.has_order.return_value = True
    llm = Mock()
    llm.generate.return_value = completion({"tool_calls": calls})
    agent = BusinessAgent(llm, tools)
    reply = agent.respond(request(ConversationHistory(), "Please check ET-1042."))
    assert "couldn't verify" in reply.text
    tools.get_order_status.assert_not_called()
    tools.get_billing_details.assert_not_called()
    tools.check_refund_eligibility.assert_not_called()


def test_multi_tool_and_follow_up_and_correction() -> None:
    llm = Mock()
    llm.generate.side_effect = [
        completion({"tool_calls": [call("get_order_status"), call("get_billing_details"),
                                   call("check_refund_eligibility")]}),
        completion({"tool_calls": [call("get_billing_details")]}),
        completion({"tool_calls": [call("get_order_status", "ET-1043")]}),
    ]
    messages = []
    agent = BusinessAgent(llm, BusinessTools(), notify=messages.append)
    history = ConversationHistory()
    first = request(history, "Check status, billing, and eligibility for ET-1042.")
    reply = agent.respond(first)
    assert "delayed" in reply.text and "2 settled charges of $24.99" in reply.text
    assert "qualifies for a refund" in reply.text and "issued" not in reply.text
    assert len(messages) == 3
    assert llm.generate.call_args.args[0].output_format == PLAN_SCHEMA
    assert agent.confirmed_order_id is None
    agent.accept(reply)
    history.remember(first.messages[-1].content, reply.text)
    follow = agent.respond(request(history, "What were the charges?"))
    assert "$24.99" in follow.text
    assert llm.generate.call_args.args[0].messages[1].content == first.messages[-1].content
    new = agent.respond(request(history, "Actually, check ET-1043."))
    assert "delivered" in new.text
    agent.accept(new)
    assert agent.confirmed_order_id == "ET-1043"
    agent.reset()
    assert agent.confirmed_order_id is None


@pytest.mark.parametrize("text", ["Check 81042", "Order 42", "Order ET-102", "ET-1042 or ET-1043",
                                  "Look up ET-9999", "Check a different order"])
def test_ambiguous_or_unknown_id_clears_previous_context(text: str) -> None:
    llm = Mock()
    agent = BusinessAgent(llm, BusinessTools())
    agent.confirmed_order_id = "ET-1042"
    reply = agent.respond(request(ConversationHistory(), text))
    assert "repeat the order ID" in reply.text
    assert agent.confirmed_order_id is None and reply.order_id is None
    llm.generate.assert_not_called()


def test_tool_error_fails_closed() -> None:
    tools = Mock(spec=BusinessTools)
    tools.has_order.return_value = True
    tools.get_order_status.side_effect = OSError("embedded record error")
    llm = Mock()
    llm.generate.return_value = completion({"tool_calls": [call("get_order_status"), call("get_billing_details")]})
    output = []
    reply = BusinessAgent(llm, tools, notify=output.append).respond(
        request(ConversationHistory(), "Status and billing for ET-1042")
    )
    assert "couldn't complete" in reply.text and "delayed" not in reply.text
    assert output == ["Tool get_order_status order_id=ET-1042: failed (OSError)."]
    tools.get_billing_details.assert_not_called()


def test_objective_fixture_has_supported_labels() -> None:
    path = Path(__file__).resolve().parents[1] / "benchmarks" / "business_tool_selection_v1.json"
    data = json.loads(path.read_text())
    assert data["version"] == 1 and len(data["cases"]) == 7
    llm = Mock()
    for case in data["cases"]:
        expected = case["expected_calls"]
        llm.reset_mock()
        llm.generate.return_value = completion({"tool_calls": expected})
        output = []
        agent = BusinessAgent(llm, BusinessTools(), notify=output.append)
        agent.confirmed_order_id = case.get("confirmed_order_id")
        reply = agent.respond(request(ConversationHistory(), case["input"]))
        assert output == [
            f"Tool {item['name']} order_id={item['arguments']['order_id']}: found." for item in expected
        ]
        assert llm.generate.call_count == bool(expected)
        if not expected:
            assert "repeat the order ID" in reply.text
