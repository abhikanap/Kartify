"""Returns, refunds, replacements, warranty, cancellations and lost parcels, decided in CODE from the policy clauses.

Why code and not the model: eligibility is date arithmetic and rule lookup. A model doing it in its head is the main
source of wrong answers ("your window is still open" when it closed last week). The model's job is to EXPLAIN the
decision. Every decision carries the clause IDs it rests on, so the explanation can cite them and the critic can check.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date

from kartify import config as C
from kartify.store import fmt, parse_store_date

RESTOCKING_FEE = 0.10
MUST_MENTION = {
    "return_window_closed": ["the change-of-mind return window has closed",
                             "a defect is still covered (replacement or warranty, with the date from the evidence)"],
    "not_returnable_category": ["this product cannot be returned for a change of mind",
                                "defects are still covered: replacement until the date in the evidence, then the warranty"],
    "warranty_claim": ["the replacement window has closed", "the warranty covers it: repair or replacement by an authorised "
                       "service partner", "a warranty claim gives no cash refund"],
    "replacement_eligible": ["free replacement or full refund (customer's choice)", "no restocking fee"],
    "return_eligible": ["the return is possible", "the refund amount and that it goes to the original payment method",
                        "any condition (seal, inspection/fee, accessories, invoice)"],
    "lost_parcel_investigation": ["a lost-parcel investigation/case is opened with its reference",
                                  "a specialist replies within 3 business days", "replacement or full refund if not found"],
    "no_charge_failed_payment": ["the payment failed so nothing was charged", "there is no refund to process"],
    "payment_dispute": ["a Payments case was opened with its reference", "never ask for bank or card details"],
    "delayed_wait": ["the parcel is past its expected date", "keep an eye on the tracking", "no new or earlier date promised"],
}
LOST_PARCEL_GRACE_DAYS = 5                       # SD-3 / SD-4


@dataclass
class Decision:
    request: str                    # return | refund | replacement | warranty | cancel | delivery | payment
    outcome: str                    # machine-readable result (see OUTCOMES)
    eligible: bool
    summary: str                    # one sentence the responder must convey
    refund_amount: float | None = None
    restocking_fee: float = 0.0
    needs_approval: bool = False    # RR-11: above the auto-approve limit a human decides
    proposed_action: str = "none"   # none | create_return | create_replacement | create_warranty_claim | open_lost_parcel_case | open_payment_case
    conditions: list[str] = field(default_factory=list)
    next_steps: list[str] = field(default_factory=list)
    clauses: list[str] = field(default_factory=list)
    must_mention: list[str] = field(default_factory=list)   # key points a complete reply has to convey

    def as_dict(self) -> dict:
        if not self.must_mention:
            # generic points for the outcome + this decision's own conditions, verbatim (e.g. "a 10% restocking fee of
            # $4.24 applies because it was opened") - a reply that drops the reason for a fee is incomplete
            self.must_mention = MUST_MENTION.get(self.outcome, []) + list(self.conditions)
        return asdict(self)


OUTCOMES = {
    "return_eligible", "return_window_closed", "not_returnable_category", "return_not_delivered_yet",
    "replacement_eligible", "warranty_claim", "warranty_expired", "lost_parcel_investigation", "delayed_wait",
    "on_the_way", "no_charge_failed_payment", "payment_dispute", "cancel_not_possible_dispatched", "cancel_already_cancelled", "not_returnable_opened", "delivered",
}


def decide(order: dict, request: str, reason: str = "unknown", item_opened: str = "unknown",
           today: date | None = None) -> Decision:
    """request: return | refund | replacement | warranty | cancel | delivery | payment
    reason: defective | damaged | wrong_item | change_of_mind | not_received | late | charged | unknown | none
    item_opened: yes | no | unknown"""
    today = today or C.STORE_DATE
    price = float(order["price_paid"])
    delivered = parse_store_date(order.get("actual_delivery"))
    expected = parse_store_date(order.get("expected_delivery"))
    rd, rp, wd = int(order["return_days_allowed"]), int(order["replacement_days_allowed"]), int(order["product_warranty"])
    cond = order["return_conditions"]
    faulty = reason in ("defective", "damaged", "wrong_item")

    # ── failed payment / cancelled orders ───────────────────────────────────────────────────────────────────
    if order["order_status"] == "Cancelled" or order["payment_status"] == "Failed":
        if reason == "charged":                      # the customer says money was taken (PC-3)
            return Decision(request, "payment_dispute", False,
                            "The payment failed and the order was cancelled, so nothing should have been charged; the "
                            "Payments team will check the reported charge with the bank and reply within 2 business days.",
                            proposed_action="open_payment_case", clauses=["PC-2", "PC-3", "ES-3"],
                            next_steps=["Open a Payments case (order ID only - never card or bank details)"])
        if request == "cancel":
            return Decision(request, "cancel_already_cancelled", False,
                            "The order is already cancelled because the payment failed; nothing was charged.",
                            clauses=["PC-2"])
        return Decision(request, "no_charge_failed_payment", False,
                        "The payment failed and the order was cancelled automatically, so nothing was charged and there "
                        "is no refund to process; any temporary bank hold is released by the bank, usually within 5-7 "
                        "business days.", clauses=["PC-2", "PC-5"])

    # ── not delivered yet ───────────────────────────────────────────────────────────────────────────────────
    if delivered is None:
        overdue = (today - expected).days if expected else 0
        if overdue > LOST_PARCEL_GRACE_DAYS:
            return Decision(request, "lost_parcel_investigation", True,
                            f"The parcel is {overdue} days past its expected delivery date ({fmt(expected)}), so a "
                            "lost-parcel investigation is opened; a specialist replies within 3 business days with the "
                            "parcel's status or a free replacement or full refund.",
                            refund_amount=price, needs_approval=True, proposed_action="open_lost_parcel_case",
                            clauses=["SD-4", "ES-1"], next_steps=["Open a lost-parcel case for a specialist"])
        if request == "cancel":
            return Decision(request, "cancel_not_possible_dispatched", False,
                            "The order has already been dispatched, so it can no longer be cancelled; the customer can "
                            "refuse the delivery and the refund is processed once it is back at the warehouse.",
                            clauses=["PC-4", "SD-5", "RR-10"])
        if request in ("return", "refund", "replacement", "warranty"):
            return Decision(request, "return_not_delivered_yet", False,
                            "The order has not been delivered yet, so a return cannot be started; the customer can refuse "
                            "the delivery, and the refund is processed once the parcel is back at the warehouse.",
                            clauses=["RR-2", "SD-5", "RR-10"])
        if overdue > 0:
            return Decision(request, "delayed_wait", False,
                            f"The parcel is {overdue} day(s) past its expected delivery date ({fmt(expected)}); delays of "
                            f"up to {LOST_PARCEL_GRACE_DAYS} days are normal, so the customer should keep an eye on the "
                            "tracking link.", clauses=["SD-3", "SD-2"])
        return Decision(request, "on_the_way", False,
                        f"The parcel is on its way and expected by {fmt(expected)}.", clauses=["SD-2", "SD-1"])

    days = (today - delivered).days

    # ── cancel after delivery ───────────────────────────────────────────────────────────────────────────────
    if request == "cancel":
        request = "return"
    if request == "delivery":
        return Decision(request, "delivered", False, f"The order was delivered on {fmt(delivered)}.", clauses=["SD-1"])

    # ── faulty, damaged or wrong item ────────────────────────────────────────────────────────────────────────
    if faulty or request in ("replacement", "warranty"):
        if days <= rp:
            needs = price > C.AUTO_APPROVE_LIMIT
            return Decision(request, "replacement_eligible", True,
                            f"The item was delivered {days} day(s) ago, inside its {rp}-day replacement window, so the "
                            f"customer can choose a free replacement or a full refund of ${price:.2f} with no restocking fee"
                            + ("; a refund above $100.00 is reviewed by a specialist within 1 business day." if needs else "."),
                            refund_amount=price, needs_approval=needs, proposed_action="create_replacement",
                            clauses=["RR-5", "WR-1", "RR-12"] + (["RR-11"] if needs else []) + ["RR-10"],
                            next_steps=["Confirm replacement or refund", "Kartify arranges collection"])
        if days <= wd:
            return Decision(request, "warranty_claim", True,
                            f"The {rp}-day replacement window has closed, but the product is under its {wd}-day warranty, "
                            "so an authorised service partner will repair or replace it; a warranty claim does not give a "
                            "cash refund.", proposed_action="create_warranty_claim", clauses=["WR-3", "WR-5"],
                            next_steps=["Open a warranty claim"])
        return Decision(request, "warranty_expired", False,
                        f"The product's {wd}-day warranty has ended, so the defect is no longer covered and no refund or "
                        "free replacement is possible.", clauses=["WR-4"])

    # ── change of mind (or reason unknown) ───────────────────────────────────────────────────────────────────
    if rd == 0:
        return Decision(request, "not_returnable_category", False,
                        f"This product cannot be returned for a change of mind; if it is defective, damaged or wrong it can "
                        f"still be replaced within {rp} days of delivery, and after that it is covered by its {wd}-day warranty.",
                        clauses=["RR-4", "RR-5", "WR-3"])
    if days > rd:
        return Decision(request, "return_window_closed", False,
                        f"The {rd}-day change-of-mind return window closed {days - rd} day(s) ago (delivered {fmt(delivered)}); "
                        f"if the item is defective it may still be covered by replacement ({rp} days) or warranty ({wd} days).",
                        clauses=["RR-3", "RR-5", "WR-3"])
    fee, conditions, clauses = 0.0, [], ["RR-3"]
    if cond == "Sealed only":
        clauses.append("RR-6")
        if item_opened == "yes":
            return Decision(request, "not_returnable_opened", False,
                            "This product can only be returned for a change of mind if the factory seal is unbroken, so an "
                            "opened item cannot be returned unless it is defective, damaged or wrong.", clauses=["RR-6", "RR-5"])
        conditions.append("the factory seal must be unbroken")
    elif cond.startswith("Open box"):
        clauses.append("RR-7")
        conditions.append("the item is inspected at the warehouse")
        if item_opened == "yes":
            fee = round(price * RESTOCKING_FEE, 2)
            conditions.append(f"a 10% restocking fee of ${fee:.2f} applies because it was opened")
        elif item_opened == "unknown":
            conditions.append(f"if it was opened, a 10% restocking fee (${price * RESTOCKING_FEE:.2f}) applies")
    elif cond.startswith("No physical damage"):
        clauses.append("RR-8")
        conditions.append("no physical damage and all original accessories included")
    elif "invoice" in cond.lower():
        clauses.append("RR-9")
        conditions.append("the invoice must be included (downloadable from the order page)")
    amount = round(price - fee, 2)
    needs = amount > C.AUTO_APPROVE_LIMIT
    clauses += ["RR-12", "RR-10"] + (["RR-11"] if needs else [])
    left = rd - days
    return Decision(request, "return_eligible", True,
                    f"A change-of-mind return is possible: delivered {days} day(s) ago, inside the {rd}-day window "
                    f"({left} day(s) left); refund ${amount:.2f} to the original payment method within 5-7 business days "
                    "after the item is received and inspected" + ("; above $100.00 a specialist approves it first." if needs else "."),
                    refund_amount=amount, restocking_fee=fee, needs_approval=needs, proposed_action="create_return",
                    conditions=conditions, clauses=clauses, next_steps=["Confirm to create the return request"])
