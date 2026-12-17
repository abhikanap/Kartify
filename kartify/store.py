"""Data access. Agents never touch SQL: they call these functions as TOOLS.

orders (read-only, course dataset)      fetch_order(order_id, customer_id) - ownership enforced in the WHERE clause
operations (writable, ours)             return_requests, support_tickets - written only after customer confirmation,
                                        and refunds above the auto-approve limit wait for a human (Support Desk)
"""
from __future__ import annotations

import contextvars
import sqlite3
import threading
import uuid
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

from kartify import config as C

_LOCK = threading.Lock()
# Simulated traffic (A/B simulation, Optuna tuning, evaluation) writes its tickets and requests here instead of the
# Support desk's database: `with store.sandbox(path): ...`
SANDBOX: contextvars.ContextVar = contextvars.ContextVar("kartify_ops_sandbox", default=None)


class sandbox:
    def __init__(self, path):
        self.path, self.token = path, None

    def __enter__(self):
        self.token = SANDBOX.set(str(self.path))
        return self

    def __exit__(self, *exc):
        SANDBOX.reset(self.token)


def parse_store_date(value) -> date | None:
    """The dataset stores 'dd-mm' (no year). The year is the simulated store year (config.STORE_YEAR)."""
    if value is None or (isinstance(value, float) and value != value) or str(value).strip() in ("", "None", "null"):
        return None
    day, month = str(value).split("-")[:2]
    return date(C.STORE_YEAR, int(month), int(day))


def fmt(d: date | None) -> str:
    return d.strftime("%d %B %Y").lstrip("0") if d else "not yet"


def _orders():
    return sqlite3.connect(f"file:{C.ORDERS_DB}?mode=ro", uri=True)


def customer_orders(customer_id: str) -> pd.DataFrame:
    with _orders() as conn:
        return pd.read_sql_query(
            "SELECT order_id, product_description, order_status, payment_status, price_paid, expected_delivery, "
            "actual_delivery FROM orders WHERE customer_id = ? ORDER BY order_date", conn, params=(customer_id.strip().upper(),))


def all_customers() -> list[str]:
    with _orders() as conn:
        return [r[0] for r in conn.execute("SELECT DISTINCT customer_id FROM orders ORDER BY 1")]


def fetch_order(order_id: str, customer_id: str) -> dict | None:
    """One order as a dict, or None. The customer_id condition stops cross-customer reads."""
    with _orders() as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM orders WHERE order_id = ? AND customer_id = ?",
                           (order_id.strip().upper(), customer_id.strip().upper())).fetchone()
    return dict(row) if row else None


def order_exists(order_id: str) -> bool:
    with _orders() as conn:
        return conn.execute("SELECT 1 FROM orders WHERE order_id = ?", (order_id.strip().upper(),)).fetchone() is not None


def order_facts(order: dict, today: date | None = None) -> list[dict]:
    """Deterministic facts with ids (F1..Fn) - the ONLY order data the responder may use, with the date maths done
    here in code. Customer-facing wording: no raw column names, no 'null'."""
    today = today or C.STORE_DATE
    o = order
    delivered = parse_store_date(o.get("actual_delivery"))
    expected = parse_store_date(o.get("expected_delivery"))
    dispatched = parse_store_date(o.get("dispatch_date"))
    ordered = parse_store_date(o.get("order_date"))
    facts = [
        ("order", f"Order {o['order_id']} is for a {o['product_description']} (product {o['product_id']}), "
                  f"placed on {fmt(ordered)}, price paid ${o['price_paid']:.2f}."),
        ("status", f"Order status: {o['order_status']}; payment status: {o['payment_status']}."),
    ]
    if o["order_status"] == "Cancelled":
        facts.append(("cancelled", "The order was cancelled because the payment failed, so it was never dispatched."))
    else:
        facts.append(("shipping", f"Dispatched on {fmt(dispatched)} with {o['shipping_partner']}, tracking number "
                                  f"{o['tracking_number']}; expected delivery {fmt(expected)}."))
        if delivered:
            days = (today - delivered).days
            late = (delivered - expected).days if expected else 0
            facts.append(("delivered", f"Delivered on {fmt(delivered)}" + (f", {late} day(s) after the expected date" if late > 0 else
                                                                         ", on or before the expected date") +
                          f"; that is {days} day(s) before today ({fmt(today)})."))
        else:
            overdue = (today - expected).days if expected else 0
            facts.append(("in_transit", "Not delivered yet." + (f" It is {overdue} day(s) past the expected delivery date."
                                                               if overdue > 0 else " It is still within the expected delivery date.")))
    rd, rp, wd = int(o["return_days_allowed"]), int(o["replacement_days_allowed"]), int(o["product_warranty"])
    facts.append(("return_terms", (f"Change-of-mind return window: {rd} day(s) from delivery; condition: {o['return_conditions']}."
                                   if rd > 0 else "This product is not eligible for change-of-mind returns.")))
    facts.append(("replacement_terms", f"Replacement for a defective, damaged or wrong item: within {rp} day(s) of delivery."))
    facts.append(("warranty_terms", f"Manufacturer warranty: {wd} days from delivery."))
    if delivered:
        from datetime import timedelta
        def end(n): return delivered + timedelta(days=n)
        facts.append(("windows", (f"Return window {'ends' if end(rd) >= today else 'ended'} on {fmt(end(rd))}; " if rd > 0 else "") +
                      f"replacement window {'ends' if end(rp) >= today else 'ended'} on {fmt(end(rp))}; "
                      f"warranty {'runs' if end(wd) >= today else 'ran'} until {fmt(end(wd))}."))
    facts.append(("today", f"Today's date is {fmt(today)}."))
    return [{"id": f"F{i}", "kind": k, "text": t} for i, (k, t) in enumerate(facts, 1)]


# ── Operations store (writable) ───────────────────────────────────────────────────────────────────────────────
def _ops():
    path = SANDBOX.get() or C.OPS_DB
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute("""CREATE TABLE IF NOT EXISTS return_requests (
        request_id TEXT PRIMARY KEY, created_at TEXT, customer_id TEXT, order_id TEXT, kind TEXT, reason TEXT,
        refund_amount REAL, restocking_fee REAL, status TEXT, needs_approval INTEGER, clauses TEXT,
        decided_by TEXT, decided_at TEXT, note TEXT, session_id TEXT)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS support_tickets (
        ticket_id TEXT PRIMARY KEY, created_at TEXT, customer_id TEXT, order_id TEXT, category TEXT, priority TEXT,
        summary TEXT, suggested_next_step TEXT, transcript TEXT, status TEXT, session_id TEXT)""")
    return conn


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def create_return_request(customer_id: str, order_id: str, kind: str, reason: str, refund_amount: float | None,
                          restocking_fee: float, needs_approval: bool, clauses: list[str], session_id: str = "") -> dict:
    rid = "RR-" + uuid.uuid4().hex[:6].upper()
    status = "pending_review" if needs_approval else "approved"
    with _LOCK, _ops() as conn:
        conn.execute("INSERT INTO return_requests VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                     (rid, _now(), customer_id, order_id, kind, reason, refund_amount, restocking_fee, status,
                      int(needs_approval), ",".join(clauses), "agent" if not needs_approval else "", "", "", session_id))
    return {"request_id": rid, "status": status, "refund_amount": refund_amount, "needs_approval": needs_approval}


def open_requests(customer_id: str, order_id: str) -> list[dict]:
    with _ops() as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute(
            "SELECT * FROM return_requests WHERE customer_id=? AND order_id=? ORDER BY created_at DESC", (customer_id, order_id))]


def recent_request_count(customer_id: str) -> int:
    with _ops() as conn:
        return conn.execute("SELECT COUNT(*) FROM return_requests WHERE customer_id=? AND created_at >= datetime('now','-30 days')",
                            (customer_id,)).fetchone()[0]


def create_ticket(customer_id: str, order_id: str, category: str, priority: str, summary: str, next_step: str,
                  transcript: str, session_id: str = "") -> dict:
    tid = "TK-" + uuid.uuid4().hex[:6].upper()
    with _LOCK, _ops() as conn:
        conn.execute("INSERT INTO support_tickets VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                     (tid, _now(), customer_id, order_id, category, priority, summary, next_step, transcript, "open", session_id))
    return {"ticket_id": tid, "priority": priority, "category": category}


def list_table(table: str) -> pd.DataFrame:
    assert table in ("return_requests", "support_tickets")
    with _ops() as conn:
        return pd.read_sql_query(f"SELECT * FROM {table} ORDER BY created_at DESC", conn)


def decide_request(request_id: str, approve: bool, reviewer: str, note: str = ""):
    with _LOCK, _ops() as conn:
        conn.execute("UPDATE return_requests SET status=?, decided_by=?, decided_at=?, note=? WHERE request_id=?",
                     ("approved" if approve else "rejected", reviewer, _now(), note, request_id))


def close_ticket(ticket_id: str):
    with _LOCK, _ops() as conn:
        conn.execute("UPDATE support_tickets SET status='closed' WHERE ticket_id=?", (ticket_id,))
