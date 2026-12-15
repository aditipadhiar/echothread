"""Deterministic read-only tools for the bundled fictional store."""

import json
import re
from dataclasses import dataclass
from importlib.resources import files
from typing import Literal

ORDER_PATTERN = re.compile(r"(?<![\w-])e[ \t]*t[ \t]*-?[ \t]*([0-9](?:[ \t]*[0-9]){3})(?![\w-]|[./][0-9]|[ \t]+[0-9])", re.I | re.ASCII)
OrderStatus = Literal["delivered", "in_transit", "delayed", "cancelled"]


class ToolError(ValueError):
    """Invalid tool arguments."""


def normalize_order_id(value: str) -> str:
    match = ORDER_PATTERN.fullmatch(value.strip()) if isinstance(value, str) else None
    if match is None:
        raise ToolError("Order ID must be ET followed by exactly four digits.")
    return "ET-" + "".join(match[1].split())


@dataclass(frozen=True, slots=True)
class Order:
    order_id: str
    status: OrderStatus
    refund_window_open: bool
    charges_cents: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class OrderStatusResult:
    status: OrderStatus


@dataclass(frozen=True, slots=True)
class RefundEligibility:
    eligible: bool
    reason: str


@dataclass(frozen=True, slots=True)
class BillingDetails:
    currency: Literal["USD"]
    settled_charges_cents: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class Lookup[T]:
    order_id: str
    value: T | None

    @property
    def found(self) -> bool:
        return self.value is not None


class BusinessTools:
    def __init__(self) -> None:
        data = json.loads(files(__package__).joinpath("orders_v1.json").read_text(encoding="utf-8"))
        if data["version"] != 1:
            raise ToolError("Unsupported synthetic order dataset version.")
        self._orders = {
            row["order_id"]: Order(
                row["order_id"], row["status"], row["refund_window_open"], tuple(row["charges_cents"])
            )
            for row in data["orders"]
        }

    def _find(self, order_id: str) -> tuple[str, Order | None]:
        canonical = normalize_order_id(order_id)
        return canonical, self._orders.get(canonical)

    def get_order_status(self, order_id: str) -> Lookup[OrderStatusResult]:
        key, order = self._find(order_id)
        return Lookup(key, OrderStatusResult(order.status) if order is not None else None)

    def check_refund_eligibility(self, order_id: str) -> Lookup[RefundEligibility]:
        key, order = self._find(order_id)
        if order is None:
            return Lookup(key, None)
        if not order.charges_cents:
            return Lookup(key, RefundEligibility(False, "there is no settled charge"))
        if order.status not in ("delayed", "delivered"):
            return Lookup(key, RefundEligibility(False, "only delayed or delivered orders qualify"))
        if not order.refund_window_open:
            return Lookup(key, RefundEligibility(False, "the refund window is closed"))
        return Lookup(key, RefundEligibility(True, "the order qualifies and its refund window is open"))

    def get_billing_details(self, order_id: str) -> Lookup[BillingDetails]:
        key, order = self._find(order_id)
        return Lookup(key, BillingDetails("USD", order.charges_cents) if order is not None else None)

    def has_order(self, order_id: str) -> bool:
        return self._find(order_id)[1] is not None
