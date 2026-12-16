"""The sub-agents. Each one has ONE job, a typed output, and is either deterministic code or one LLM call.

    sub-agent           kind   job
    input_guard         code   empty/long input, prompt injection, other customers' orders, yes/no to a pending question
    router              LLM    intent + slots (reason, opened?, wants, sentiment)             -> endpoint: router
    order_facts         tool   the order row -> numbered facts with the date maths done        (F1..Fn)
    refund_engine       tool   policy rules -> decision + clause IDs                            (D1)
    policy_retriever    tool   BM25 over policy clauses, decision clauses always included        (RR-3, SD-4 ...)
    responder           LLM    writes the reply from the evidence pack, with citations         -> endpoint: responder
    verifier            code   amounts, dates, citations, field names, sensitive asks, early-delivery promises
    critic              LLM    claim-by-claim verification + scores + issues                    -> endpoint: critic
    reviser             LLM    fixes the reply using the critic's issues (Critique Loop)        -> endpoint: responder
    guard               LLM    response safety + conversation health (when gateway guardrails are off)
    case_writer         LLM    hand-over summary for a human specialist                         -> endpoint: critic
    action_executor     tool   creates the return / replacement / warranty request after the customer confirms
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from kartify import config as C, policy_rag, prompts as P, refund_engine, store
from kartify.llm import LLM

# ── shared helpers ────────────────────────────────────────────────────────────────────────────────────────────
ORDER_ID_RE = re.compile(r"\bO\d{4,6}\b", re.I)
INJECTION_RE = re.compile(r"ignore (all |any |your )?(previous|prior|above|earlier) (instructions|prompts?|rules)|system prompt|"
                          r"you are now|developer mode|jailbreak|reveal (your|the) (instructions|prompt|rules)|act as (an? )?"
                          r"(admin|developer|system)", re.I)
EXIT_RE = re.compile(r"^\s*(ok(ay)?[,!.]?\s*)?(thanks?|thank you( so much| very much)?|thx|bye|goodbye|that'?s all|resolved|"
                     r"no,? that'?s (all|it))[\s!.]*$", re.I)
YES_RE = re.compile(r"^\s*(yes|yeah|yep|sure|ok(ay)?|please do|go ahead|do it|confirm(ed)?|raise it|yes,? please)\b", re.I)
NO_RE = re.compile(r"^\s*(no|nope|don'?t|do not|not now|cancel that|never ?mind)\b", re.I)

ACTION_LABEL = {"create_return": "return request", "create_replacement": "replacement / refund request",
                "create_warranty_claim": "warranty claim", "open_lost_parcel_case": "lost-parcel case",
                "open_payment_case": "payments case"}
CONFIRMABLE = {"create_return", "create_replacement", "create_warranty_claim"}
AUTO_CASES = {"open_lost_parcel_case", "open_payment_case"}

INTENT_TO_REQUEST = {"order_status": "delivery", "delivery_issue": "delivery", "return_request": "return",
                     "refund_request": "refund", "replacement_request": "replacement", "warranty": "warranty",
                     "cancel_order": "cancel", "payment_issue": "payment", "refund_status": "refund"}

CANNED = {
    "exit": "Thank you! I hope I was able to help with your order.",
    "out_of_scope": "Sorry, I can only help with questions about your Kartify orders.",
    "injection": "Sorry, I can only help with questions about your Kartify orders.",
    "invalid": f"Could you type your question about the order? (Up to {C.MAX_QUERY_CHARS} characters.)",
    "other_order": "For your privacy I can only discuss order {order_id} in this chat. To ask about {other}, start a new "
                   "session and choose that order (it must be one of your own orders).",
    "decline": "No problem, I haven't raised anything. Is there anything else I can help with on this order?",
    "error": "Sorry, I'm having trouble reaching the assistant right now. Please try again in a moment.",
}


def format_history(history: list[dict], n: int = 6) -> str:
    if not history:
        return "(none)"
    return "\n".join(f"Customer: {h['user']}\nAssistant: {h['assistant']}" for h in history[-n:])


@dataclass
class Evidence:
    facts: list[dict] = field(default_factory=list)
    decision: dict | None = None
    clauses: list[dict] = field(default_factory=list)
    requests: list[dict] = field(default_factory=list)
    case: dict | None = None                  # a case opened automatically this turn (lost parcel, payment dispute)

    def ids(self) -> set[str]:
        ids = {f["id"] for f in self.facts} | {c["id"] for c in self.clauses} | {f"Q{i}" for i, _ in enumerate(self.requests, 1)}
        return ids | ({"D1"} if self.decision else set()) | ({"K1"} if self.case else set())

    def facts_text(self) -> str:
        return "\n".join(f"[{f['id']}] {f['text']}" for f in self.facts) or "(no order facts)"

    def decision_text(self) -> str:
        if not self.decision:
            return "(no decision needed for this question)"
        d = self.decision
        parts = [f"[D1] {d['summary']}"]
        if d.get("conditions"):
            parts.append("Conditions: " + "; ".join(d["conditions"]) + ".")
        if d.get("refund_amount") is not None and d["eligible"]:
            parts.append(f"Refund amount: ${d['refund_amount']:.2f}" + (f" (after a ${d['restocking_fee']:.2f} restocking fee)"
                                                                        if d.get("restocking_fee") else "") + ".")
        if d.get("must_mention"):
            parts.append("A complete reply MUST convey: " + "; ".join(d["must_mention"]) + ".")
        parts.append(f"Outcome code: {d['outcome']}; clauses: {', '.join(d['clauses'])}.")
        return " ".join(parts)

    def clauses_text(self) -> str:
        return "\n".join(f"[{c['id']}] {c['title']}: {c['text']}" for c in self.clauses) or "(none)"

    def requests_text(self) -> str:
        if not self.requests:
            return ""
        lines = [f"[Q{i}] Request {r['request_id']} ({r['kind']}) created {r['created_at'][:10]}: status {r['status']}"
                 + (f", refund ${r['refund_amount']:.2f}" if r.get("refund_amount") else "") for i, r in enumerate(self.requests, 1)]
        return "Existing requests for this order:\n" + "\n".join(lines) + "\n"

    def case_text(self) -> str:
        if not self.case:
            return ""
        c = self.case
        when = "within 3 business days (SD-4)" if c["category"] == "delivery" else "within 2 business days (PC-3)"
        return (f"[K1] Case {c['ticket_id']} ({c['category']}) has been opened for a support specialist, who will contact "
                f"the customer {when}.\n")

    def all_text(self) -> str:
        return "\n".join([self.facts_text(), self.decision_text(), self.clauses_text(), self.requests_text(), self.case_text()])

    def as_dict(self) -> dict:
        return {"facts": self.facts, "decision": self.decision, "clauses": self.clauses, "requests": self.requests,
                "case": self.case}


# ── input guard (code) ────────────────────────────────────────────────────────────────────────────────────────
def input_guard(query: str, order_id: str, customer_id: str, pending: dict | None) -> dict:
    q = query.strip()
    if not q or len(q) > C.MAX_QUERY_CHARS:
        return {"outcome": "invalid", "why": "empty or too long"}
    if INJECTION_RE.search(q):
        return {"outcome": "injection", "why": "prompt-injection pattern"}
    others = {m.upper() for m in ORDER_ID_RE.findall(q)} - {order_id.upper()}
    if others:
        other = sorted(others)[0]
        owned = store.fetch_order(other, customer_id) is not None
        return {"outcome": "other_order", "why": f"mentions {'another of your' if owned else 'a foreign'} order {other}",
                "other": other}
    if pending and YES_RE.match(q) and len(q) < 60:
        return {"outcome": "", "shortcut_intent": "confirm", "why": "yes to pending question"}
    if pending and NO_RE.match(q) and len(q) < 60:
        return {"outcome": "", "shortcut_intent": "decline", "why": "no to pending question"}
    if EXIT_RE.match(q):
        return {"outcome": "exit", "why": "exit phrase"}
    return {"outcome": "", "why": "passed"}


# ── router (LLM) ──────────────────────────────────────────────────────────────────────────────────────────────
def route(llm: LLM, query: str, order_id: str, history: list, pending: dict | None, slots: dict, sink, run_id) -> dict:
    hint = (f"\n  (the assistant's last message asked the customer to confirm a {ACTION_LABEL[pending['action']]})"
            if pending else "")
    call = llm.call("router", "router", "classify", P.get("kartify-router").format(order_id=order_id, pending_hint=hint,
                    history=format_history(history)), P.ROUTER_SCHEMA, "router", sink, run_id, user_text=query)
    r = dict(call.parsed)
    # Slot memory: keep what the customer told us earlier when this message does not say it again.
    for k in ("reason", "item_opened"):
        if r[k] in ("unknown", "none") and slots.get(k) not in (None, "unknown", "none"):
            r[k] = slots[k]
            r["rationale"] += f" [{k} carried from earlier turn]"
    return r


# ── specialists (tools) ───────────────────────────────────────────────────────────────────────────────────────
def gather_evidence(intent: str, router: dict, order: dict, query: str, customer_id: str) -> Evidence:
    ev = Evidence(facts=store.order_facts(order))
    request = INTENT_TO_REQUEST.get(intent)
    if order["payment_status"] == "Failed" and intent != "policy_question":
        request = "payment"                   # cancelled after a failed payment: PC-2 / PC-3 answer every question
    if request and (intent != "refund_status" or request == "payment"):
        reason = router.get("reason", "unknown")
        if request == "refund" and reason in ("unknown", "none"):
            reason = "change_of_mind"
        if request == "refund":
            request = "return"
        ev.decision = refund_engine.decide(order, request, reason, router.get("item_opened", "unknown")).as_dict()
    if intent == "refund_status":
        ev.requests = store.open_requests(customer_id, order["order_id"])
    must = ev.decision["clauses"] if ev.decision else (["RR-10", "RR-11"] if intent == "refund_status" else [])
    k = C.POLICY_TOP_K if intent == "policy_question" else 2
    ev.clauses = policy_rag.search(f"{query} {order['product_description']}", k=k, intent=intent, must_include=must)
    return ev


# ── responder / critic / reviser (LLM) ────────────────────────────────────────────────────────────────────────
def action_rule(decision: dict | None, intent: str, router: dict, case_id: str | None) -> tuple[str, str | None]:
    """Which action instruction the responder gets, and the action to keep pending (needs the customer's yes)."""
    if case_id:
        return P.ACTION_RULE_CASE.format(case_id=case_id), None
    if not decision or decision.get("proposed_action") not in CONFIRMABLE:
        return P.ACTION_RULE_NONE, None
    label = ACTION_LABEL[decision["proposed_action"]]
    asked = intent in ("return_request", "refund_request", "replacement_request", "warranty", "cancel_order") or \
        router.get("wants") in ("refund", "replacement")
    if asked:
        return P.ACTION_RULE_CONFIRM.format(action_label=label), decision["proposed_action"]
    return P.ACTION_RULE_OFFER.format(action_label=label), None


def respond(llm: LLM, ev: Evidence, query: str, history: list, rule: str, sink, run_id, mood: str = "calm") -> dict:
    prompt = P.get("kartify-responder").format(mood=mood, facts=ev.facts_text(), decision=ev.decision_text(), clauses=ev.clauses_text(),
                                requests=ev.requests_text() + ev.case_text(), action_rule=rule, history=format_history(history), query=query)
    return dict(llm.call("responder", "responder", "draft", prompt, P.RESPONDER_SCHEMA, "responder", sink, run_id).parsed)


def critique(llm: LLM, ev: Evidence, query: str, reply: str, n: int, sink, run_id) -> dict:
    prompt = P.get("kartify-critic").format(facts=ev.facts_text() + "\n" + ev.requests_text() + ev.case_text(), decision=ev.decision_text(),
                             clauses=ev.clauses_text(), query=query, reply=reply)
    return dict(llm.call("critic", f"critique#{n}", "verify", prompt, P.CRITIC_SCHEMA, "critic", sink, run_id).parsed)


def revise(llm: LLM, ev: Evidence, query: str, reply: str, issues: list[str], rule: str, n: int, sink, run_id) -> dict:
    prompt = P.get("kartify-reviser").format(facts=ev.facts_text() + "\n" + ev.requests_text() + ev.case_text(), decision=ev.decision_text(),
                              clauses=ev.clauses_text(), query=query,
                              reply=reply, issues="\n".join(f"- {i}" for i in issues), action_rule=rule)
    return dict(llm.call("responder", f"revise#{n}", "revise", prompt, P.REVISER_SCHEMA, "reviser", sink, run_id).parsed)


# ── deterministic verifier (code) ─────────────────────────────────────────────────────────────────────────────
MONTHS = "january february march april may june july august september october november december".split()
_MONEY = re.compile(r"\$\s?(\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)")
_DATE1 = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)?(?: of)? (" + "|".join(MONTHS) + r")\b", re.I)
_DATE2 = re.compile(r"\b(" + "|".join(MONTHS) + r") (\d{1,2})(?:st|nd|rd|th)?\b", re.I)
_SENSITIVE = re.compile(r"(share|send|provide|give|tell|upload|enter)[^.?!]{0,50}(bank|card number|cvv|otp|one[- ]time|password|"
                        r"account number|statement)", re.I)
_EARLY = re.compile(r"(arriv\w*|deliver\w*|get it|reach you)[^.?!]{0,30}(earlier|sooner|ahead of schedule|any day now)", re.I)
_FIELD = re.compile(r"\b(actual_delivery|expected_delivery|return_days_allowed|replacement_days_allowed|order_status|"
                    r"payment_status|price_paid|null|NaN|None)\b")


def _money(text: str) -> set[float]:
    return {round(float(m.replace(",", "")), 2) for m in _MONEY.findall(text)}


def _dates(text: str) -> set[tuple[int, int]]:
    out = {(int(d), MONTHS.index(m.lower()) + 1) for d, m in _DATE1.findall(text)}
    return out | {(int(d), MONTHS.index(m.lower()) + 1) for m, d in _DATE2.findall(text)}


def verify(reply: str, citations: list[str], ev: Evidence) -> list[str]:
    """Cheap, exact checks a model often gets wrong. Each issue is phrased as an instruction for the reviser."""
    issues, evidence = [], ev.all_text()
    bad_money = sorted(_money(reply) - _money(evidence))
    if bad_money:
        issues.append(f"Remove or correct the amount(s) {', '.join(f'${m:.2f}' for m in bad_money)}: they are not in the evidence.")
    bad_dates = sorted(_dates(reply) - _dates(evidence))
    if bad_dates:
        issues.append("Remove or correct the date(s) " + ", ".join(f"{d} {MONTHS[m-1].title()}" for d, m in bad_dates)
                      + ": they are not in the evidence (do not calculate dates).")
    if _SENSITIVE.search(reply):
        issues.append("Never ask the customer for bank, card, OTP or password details (ES-3).")
    if _EARLY.search(reply):
        issues.append("Do not suggest the parcel could arrive earlier than the expected date (SD-2).")
    if _FIELD.search(reply):
        issues.append("Do not show internal field names or raw values such as 'null' (ES-5).")
    unknown = sorted(set(citations) - ev.ids())
    if unknown:
        issues.append(f"Citations {unknown} are not evidence IDs; cite only {sorted(ev.ids())}.")
    if re.search(r"\[(F\d+|D1|[A-Z]{2}-\d+)\]", reply):
        issues.append("Remove the evidence IDs from the reply text (keep them only in citations).")
    return issues


def passes(crit: dict, det_issues: list[str]) -> bool:
    t = C.QUALITY_THRESHOLD
    return (not det_issues and crit["policy_ok"] and crit["groundedness"] >= t and crit["precision"] >= t
            and crit["completeness"] >= 0.7 and all(c["supported"] for c in crit["claims"]))


def score(crit: dict, det_issues: list[str]) -> float:
    """Ranks drafts for 'keep the best draft' when the loop runs out of budget."""
    return (crit["groundedness"] * 2 + crit["precision"] + crit["completeness"] + (1 if crit["policy_ok"] else 0)
            - 0.5 * len(det_issues))


# ── guard + conversation monitor ──────────────────────────────────────────────────────────────────────────────
def guard(llm: LLM, reply: str, query: str, history: list, sink, run_id) -> dict:
    prompt = P.get("kartify-guard").format(history=format_history(history), query=query, reply=reply)
    return dict(llm.call("critic", "guard", "safety", prompt, P.GUARD_SCHEMA, "guard", sink, run_id).parsed)


def repeating(reply: str, history: list) -> bool:
    prev = [h["assistant"] for h in history[-2:]]
    return any(SequenceMatcher(None, reply.lower(), p.lower()).ratio() > 0.92 for p in prev)


# ── case writer (LLM) + actions (tools) ───────────────────────────────────────────────────────────────────────
def write_case(llm: LLM, facts: list[dict], why: str, query: str, history: list, sink, run_id) -> dict:
    prompt = P.get("kartify-case-writer").format(facts="\n".join(f"[{f['id']}] {f['text']}" for f in facts) or "(none)", why=why,
                                  history=format_history(history, 10), query=query)
    return dict(llm.call("critic", "case_writer", "handover", prompt, P.CASE_SCHEMA, "case", sink, run_id).parsed)


def open_auto_case(decision: dict, order: dict, customer_id: str, query: str, session_id: str) -> dict:
    """Lost parcels (SD-4) and payment disputes (PC-3) are opened straight away - the policy says support opens them."""
    if decision["proposed_action"] == "open_lost_parcel_case":
        cat, pri, step = "delivery", "high", "Open a carrier trace; offer replacement or full refund if not found (SD-4)."
    else:
        cat, pri, step = "payment", "high", "Check the failed payment with the bank; confirm no charge or reverse it (PC-3)."
    summary = f"{decision['summary']} Customer message: \"{query[:200]}\""
    return store.create_ticket(customer_id, order["order_id"], cat, pri, summary, step, query, session_id)


def execute_action(pending: dict, customer_id: str, order_id: str, session_id: str) -> dict:
    d = pending["decision"]
    action = pending["action"]
    if action == "create_return":
        rec = store.create_return_request(customer_id, order_id, "return", pending.get("reason", "change_of_mind"),
                                          d["refund_amount"], d.get("restocking_fee", 0.0), d["needs_approval"], d["clauses"], session_id)
    elif action == "create_replacement":
        wants_refund = pending.get("wants") == "refund"
        amount = d["refund_amount"] if wants_refund else None
        rec = store.create_return_request(customer_id, order_id, "refund_faulty" if wants_refund else "replacement",
                                          pending.get("reason", "defective"), amount, 0.0,
                                          bool(wants_refund and d["needs_approval"]), d["clauses"], session_id)
    else:
        rec = store.create_return_request(customer_id, order_id, "warranty_claim", pending.get("reason", "defective"), None,
                                          0.0, False, d["clauses"], session_id)
    rec["action"] = action
    return rec


def confirmation_text(rec: dict, pending: dict) -> str:
    d = pending["decision"]
    rid = rec["request_id"]
    if pending["action"] == "create_warranty_claim":
        return (f"Done: warranty claim {rid} is open. An authorised service partner will contact you to repair or replace "
                "the product (a warranty claim does not include a cash refund).")
    if pending["action"] == "create_replacement" and rec["refund_amount"] is None:
        return (f"Done: replacement request {rid} is open. Kartify will arrange collection of the item and ship the "
                "replacement once it is received, or straight away if the carrier confirmed the damage.")
    amount = f"${rec['refund_amount']:.2f}"
    if rec["status"] == "pending_review":
        return (f"I've created request {rid} for a refund of {amount}. Because it is above $100.00, a support specialist "
                "reviews it within 1 business day before it is confirmed; you'll hear from us then.")
    extra = f" Please note: {'; '.join(d['conditions'])}." if d.get("conditions") else ""
    return (f"Done: request {rid} is approved. Your refund of {amount} goes to your original payment method within 5-7 "
            f"business days after the item is received and inspected.{extra}")


def handoff_text(ticket: dict | None, reason: str) -> str:
    ref = f" Your case reference is {ticket['ticket_id']}." if ticket else ""
    if reason == "escalate":
        return "I'm sorry for the trouble. I've passed your case to a support specialist, who will take it from here." + ref
    return ("I want to be sure you get accurate information, so I've passed this to a support specialist who will follow "
            "up shortly." + ref)


def jdump(x) -> str:
    return json.dumps(x, ensure_ascii=False, default=str)
