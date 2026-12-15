"""Bounded structured tool selection with replies rendered from trusted records."""

import re
from collections.abc import Callable
from dataclasses import dataclass, replace

from echothread.business_tools import (
    ORDER_PATTERN, BillingDetails, BusinessTools, Lookup, OrderStatusResult,
    RefundEligibility, ToolError, normalize_order_id,
)
from echothread.evaluation.structured import parse_json, validate_json_schema
from echothread.llm import ChatMessage, ChatRequest, LLMError, LLMProvider

MAX_TOOL_CALLS = 3
TOOL_NAMES = ("get_order_status", "check_refund_eligibility", "get_billing_details")
PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "tool_calls": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "enum": list(TOOL_NAMES)},
                    "arguments": {
                        "type": "object", "properties": {"order_id": {"type": "string"}},
                        "required": ["order_id"], "additionalProperties": False,
                    },
                },
                "required": ["name", "arguments"], "additionalProperties": False,
            },
        },
    },
    "required": ["tool_calls"], "additionalProperties": False,
}
PLANNER_PROMPT = (
    "Select read-only tools for a fictional store. Return only the requested JSON schema. "
    "Use get_order_status for delivery or order status, check_refund_eligibility for refund questions, "
    "and get_billing_details for payment or charge questions. Choose multiple distinct tools only "
    "when requested. For a follow-up, use the conversation to identify the requested check. "
    "Every call must copy the verified order ID supplied separately. Never guess an ID or select a "
    "mutation. If the user only greeted you or no check can be inferred, return an empty tool_calls array."
)
_REPLACEMENT = re.compile(r"\b(?:another|different|new|wrong) order\b|\border (?:id|number)\s*(?:is|:)|\b(?:actually|correction|i meant)\b", re.I)
_SUSPECT_ID = re.compile(r"(?<!\w)[0-9]{4,}(?!\w)|(?<!\w)e[ \t]*t\b|\border[ \t#:-]+[0-9]+\b|^\s*[0-9]+[.!?]?\s*$", re.I)
_GREETING = re.compile(r"\s*(?:hi|hello|hey|thanks|thank you)[.! ]*\s*", re.I)
_CLARIFY = "Please repeat the order ID. Start with E T, then say the four digits."


@dataclass(frozen=True, slots=True)
class AgentReply:
    text: str
    order_id: str | None = None
    llm_seconds: float | None = None


def _money(cents: int) -> str:
    return f"${cents // 100}.{cents % 100:02d}"


def _render(results: list[Lookup]) -> str:
    phrases = []
    for result in results:
        value = result.value
        if isinstance(value, OrderStatusResult):
            phrases.append(f"the order is {value.status.replace('_', ' ')}")
        elif isinstance(value, RefundEligibility):
            if value.eligible:
                phrases.append("it qualifies for a refund")
            else:
                phrases.append(f"it is not refund-eligible because {value.reason}")
        elif isinstance(value, BillingDetails):
            charges = value.settled_charges_cents
            if not charges:
                phrases.append("there are no settled charges")
            elif len(set(charges)) == 1 and len(charges) > 1:
                phrases.append(f"there are {len(charges)} settled charges of {_money(charges[0])} each")
            else:
                amounts = ", ".join(_money(amount) for amount in charges)
                phrases.append(f"settled charges total {_money(sum(charges))} ({amounts})"
                               if len(charges) > 1 else f"the settled charge is {amounts}")
    label = results[0].order_id
    return f"For {label}, " + "; ".join(phrases) + "."


class BusinessAgent:
    def __init__(
        self, llm: LLMProvider, tools: BusinessTools, *,
        notify: Callable[[str], None] = print,
    ) -> None:
        self.llm, self.tools, self.notify = llm, tools, notify
        self.confirmed_order_id: str | None = None
        self._registry = {
            "get_order_status": tools.get_order_status,
            "check_refund_eligibility": tools.check_refund_eligibility,
            "get_billing_details": tools.get_billing_details,
        }

    def reset(self) -> None:
        self.confirmed_order_id = None

    def accept(self, reply: AgentReply) -> None:
        if reply.order_id is not None:
            self.confirmed_order_id = reply.order_id

    def respond(self, request: ChatRequest) -> AgentReply:
        transcript = request.messages[-1].content
        matches = {normalize_order_id(match.group()) for match in ORDER_PATTERN.finditer(transcript)}
        remainder = ORDER_PATTERN.sub(" ", transcript)
        if len(matches) > 1 or _SUSPECT_ID.search(remainder) or (not matches and _REPLACEMENT.search(transcript)):
            self.reset()
            return AgentReply(_CLARIFY)
        if matches:
            order_id = next(iter(matches))
            if order_id != self.confirmed_order_id:
                self.reset()
            if not self.tools.has_order(order_id):
                return AgentReply("I couldn't find that order. " + _CLARIFY)
        else:
            order_id = self.confirmed_order_id
        if _GREETING.fullmatch(transcript):
            return AgentReply("I can check order status, refund eligibility, or billing. What would you like to check?")
        if order_id is None:
            return AgentReply(_CLARIFY)

        prompt = ChatMessage("system", f"{PLANNER_PROMPT} Verified order ID: {order_id}.")
        plan = self.llm.generate(replace(
            request, messages=(prompt, *request.messages[1:]), output_format=PLAN_SCHEMA,
            temperature=0.0, max_output_tokens=max(request.max_output_tokens, 192),
        ))
        if not plan.completed or plan.done_reason == "length":
            raise LLMError("Tool selection was incomplete.")
        try:
            data = parse_json(plan.text)
            error = validate_json_schema(data, PLAN_SCHEMA)
            if error:
                raise ToolError(error)
            calls = data["tool_calls"]
            if len(calls) > MAX_TOOL_CALLS:
                raise ToolError("Tool execution limit exceeded.")
            selected = []
            for call in calls:
                name = call["name"]
                key = normalize_order_id(call["arguments"]["order_id"])
                if key != order_id:
                    raise ToolError("Selected ID does not match the verified ID.")
                if name in selected:
                    raise ToolError("Repeated tool call.")
                selected.append(name)
        except (ValueError, RecursionError):
            self.notify("Tool plan rejected; no tools executed.")
            return AgentReply(
                "I couldn't verify the requested check. Please ask for order status, billing, or refund eligibility.",
                order_id, plan.response_duration_seconds,
            )
        if not selected:
            return AgentReply(
                "Would you like me to check order status, billing, or refund eligibility?",
                order_id, plan.response_duration_seconds,
            )
        results = []
        for name in selected:
            try:
                result = self._registry[name](order_id)
            except Exception as exc:
                self.notify(f"Tool {name} order_id={order_id}: failed ({type(exc).__name__}).")
                return AgentReply("I couldn't complete the lookup. Please try again.",
                                  order_id, plan.response_duration_seconds)
            self.notify(f"Tool {name} order_id={order_id}: {'found' if result.found else 'not found'}.")
            if not result.found:
                self.reset()
                return AgentReply("I couldn't find that order. " + _CLARIFY,
                                  llm_seconds=plan.response_duration_seconds)
            results.append(result)
        return AgentReply(_render(results), order_id, plan.response_duration_seconds)
