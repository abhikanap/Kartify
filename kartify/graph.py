"""The LangGraph workflow for one customer turn, its trace, and the chat Session that owns the memory.

                         ┌──────────── yes / no to a pending question ───────────────┐
    input_guard ─► router ─► specialists ─► responder ─► critique ⇄ revise ─► guard ─► finalize
         │           │        (facts·engine·policy)         │ budget spent:            ▲   ▲
         │           ├─ confirm / decline ─► action ────────┼──────────────────────────┘   │
         │           ├─ escalate / angry ─► escalate (case writer) ◄── blocked / low quality│
         └───────────┴─ exit · out of scope · injection · other order ─────────────────────┘

Patterns: Router · Plan-and-Execute over specialist tools · Evidence pack with citations · deterministic decisions ·
Chain-of-Verification critic · Critique Loop (bounded) with best-draft selection · guardrails at three layers ·
human-in-the-loop (customer confirmation + specialist approval) · escalation with an AI-written hand-over.

Swappable reply composition: the session's workflow pattern (kartify/patterns.py, chosen in Admin or by an A/B test)
decides how the reply is written. critique_loop uses the responder/critique/revise nodes above; every other pattern
runs in the `compose` node and then joins the same guard. Comparison and shadow runs reuse the turn's evidence pack.
"""
from __future__ import annotations

import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from kartify import agents as A, config as C, store, tracking
from kartify.llm import LLM, GuardrailBlocked, LLMCall, LLMError, describe, local_guard_on, mode
from kartify.logging_setup import get_logger, preview

log = get_logger("kartify.graph")
SPAN_TYPE = {"input_guard": "GUARDRAIL", "router": "AGENT", "specialists": "TOOL", "responder": "AGENT", "compose": "AGENT",
             "critique": "EVALUATOR", "revise": "AGENT", "guard": "GUARDRAIL", "action": "TOOL", "escalate": "AGENT",
             "finalize": "CHAIN"}


# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Turn trace
# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
@dataclass
class TurnTrace:
    run_id: str
    session_id: str
    customer_id: str
    order_id: str
    query: str
    started_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    steps: list[dict] = field(default_factory=list)
    calls: list[LLMCall] = field(default_factory=list)
    outcome: str = ""
    final_response: str = ""
    duration_s: float = 0.0
    mlflow_trace_id: str | None = None
    pattern: str = "critique_loop"
    _t0: float = field(default_factory=time.perf_counter)

    @contextmanager
    def step(self, node: str, label: str | None = None):
        rec = {"node": label or node, "kind": node, "status": "ok", "summary": "", "duration_s": 0.0, "start_s": 0.0,
               "call_ids": [], "error": "", "detail": {}}
        rec["start_s"] = round(time.perf_counter() - self._t0, 2)
        before = len(self.calls)
        t0 = time.perf_counter()
        log.info("▶ %s", rec["node"], extra={"run_id": self.run_id})
        with tracking.span(f"node.{rec['node']}", SPAN_TYPE.get(node, "CHAIN")) as sp:
            try:
                yield rec
            except Exception as exc:
                rec["status"], rec["error"] = "error", f"{type(exc).__name__}: {exc}"
                raise
            finally:
                rec["duration_s"] = round(time.perf_counter() - t0, 2)
                rec["call_ids"] = [c.call_id for c in self.calls[before:]]
                sp.set_outputs({"status": rec["status"], "summary": rec["summary"], **({"error": rec["error"]} if rec["error"] else {})})
                self.steps.append(rec)
                log.info("■ %s %s %.1fs %s", rec["node"], rec["status"], rec["duration_s"], preview(rec["summary"] or rec["error"], 200),
                         extra={"run_id": self.run_id})

    def totals(self) -> dict:
        t = {k: sum(int(c.usage.get(k, 0)) for c in self.calls)
             for k in ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_output_tokens")}
        return {"llm_calls": len(self.calls), "failed_calls": sum(not c.ok for c in self.calls),
                "llm_seconds": round(sum(c.duration_s for c in self.calls), 1), **t}

    def record(self) -> dict:
        return {"run_id": self.run_id, "session_id": self.session_id, "customer_id": self.customer_id,
                "order_id": self.order_id, "query": self.query, "started_at": self.started_at, "duration_s": self.duration_s,
                "outcome": self.outcome, "final_response": self.final_response, "mlflow_trace_id": self.mlflow_trace_id,
                "pattern": self.pattern,
                "totals": self.totals(), "steps": self.steps, "calls": [c.record() for c in self.calls]}


# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
# State
# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
class TurnState(TypedDict, total=False):
    query: str
    cust_id: str
    order_id: str
    session_id: str
    history: list
    slots: dict
    pending: dict | None
    gate: dict
    intent: str
    routing: dict
    evidence: dict
    rule: str
    new_pending: dict | None
    case: dict | None
    draft: dict
    drafts: list
    revisions: int
    crit: dict
    outcome: str
    escalate_reason: str
    final_response: str
    citations: list
    created: dict | None
    ended: bool
    error: str
    pattern: str
    pattern_steps: list
    pattern_meta: dict


def _ctx(config) -> tuple[TurnTrace, LLM]:
    return config["configurable"]["trace"], config["configurable"]["llm"]


# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Nodes
# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
def n_input_guard(state: TurnState, config):
    tr, _ = _ctx(config)
    with tr.step("input_guard") as s:
        g = A.input_guard(state["query"], state["order_id"], state["cust_id"], state.get("pending"))
        s["summary"] = g["why"]
        s["detail"] = g
        return {"gate": g, "outcome": g["outcome"], "intent": g.get("shortcut_intent", "")}


def n_router(state: TurnState, config):
    tr, llm = _ctx(config)
    with tr.step("router") as s:
        try:
            r = A.route(llm, state["query"], state["order_id"], state["history"], state.get("pending"),
                        state.get("slots", {}), tr.calls, tr.run_id)
        except GuardrailBlocked as exc:
            s["status"], s["summary"] = "warn", f"gateway guardrail '{exc.guardrail}' blocked the request"
            return {"outcome": "injection", "error": str(exc)}
        except LLMError as exc:
            s["status"], s["error"] = "error", str(exc)
            return {"outcome": "error", "error": str(exc)}
        s["summary"] = f"{r['intent']} · reason={r['reason']} · opened={r['item_opened']} · wants={r['wants']} · " \
                       f"{r['sentiment']} ({r['confidence']:.2f})"
        s["detail"] = r
        out = {"routing": r, "intent": r["intent"]}
        if r["intent"] in ("exit", "out_of_scope"):
            out["outcome"] = r["intent"]
        elif r["intent"] == "escalate_human" or r["sentiment"] == "angry":
            out["escalate_reason"] = "customer asked for a person" if r["intent"] == "escalate_human" else "customer is angry"
        elif r["intent"] in ("confirm", "decline") and not state.get("pending"):
            out["intent"] = "policy_question" if r["intent"] == "confirm" else "exit"
        return out


def n_specialists(state: TurnState, config):
    """Plan-and-execute over deterministic tools: order facts -> policy engine -> policy retrieval -> auto cases."""
    tr, _ = _ctx(config)
    with tr.step("specialists") as s:
        order = store.fetch_order(state["order_id"], state["cust_id"])
        with tracking.span("tool.fetch_order", "TOOL", inputs={"order_id": state["order_id"], "customer_id": state["cust_id"]}) as sp:
            sp.set_outputs(order)
        if not order:
            s["status"], s["summary"] = "error", "order not found for this customer"
            return {"outcome": "error", "error": "order not found"}
        routing = state.get("routing") or {"reason": "unknown", "item_opened": "unknown", "wants": "none"}
        ev = A.gather_evidence(state["intent"], routing, order, state["query"], state["cust_id"])
        with tracking.span("tool.order_facts", "TOOL", inputs={"order_id": order["order_id"]}) as sp:
            sp.set_outputs(ev.facts)
        if ev.decision:
            with tracking.span("tool.refund_engine", "TOOL", inputs={"intent": state["intent"], **routing}) as sp:
                sp.set_outputs(ev.decision)
        with tracking.span("retriever.policy_search", "RETRIEVER", inputs={"query": state["query"], "intent": state["intent"]}) as sp:
            sp.set_outputs([{"page_content": f"{c['title']}: {c['text']}", "metadata": {"doc_uri": c["id"], "score": c["score"],
                             "why": c["why"]}} for c in ev.clauses])
        case = None
        if ev.decision and ev.decision["proposed_action"] in A.AUTO_CASES:
            case = A.open_auto_case(ev.decision, order, state["cust_id"], state["query"], state["session_id"])
            with tracking.span("tool.create_ticket", "TOOL", inputs={"action": ev.decision["proposed_action"]}) as sp:
                sp.set_outputs(case)
        ev.case = case
        rule, pending_action = A.action_rule(ev.decision, state["intent"], routing, case["ticket_id"] if case else None)
        new_pending = None
        if pending_action:
            new_pending = {"action": pending_action, "decision": ev.decision, "reason": routing.get("reason"),
                           "wants": routing.get("wants")}
        d = ev.decision
        s["summary"] = (f"{len(ev.facts)} facts · decision={d['outcome'] if d else '-'} · clauses="
                        f"{','.join(c['id'] for c in ev.clauses)}" + (f" · case {case['ticket_id']}" if case else "")
                        + (f" · pending {pending_action}" if pending_action else ""))
        s["detail"] = {"decision": d, "clauses": [c["id"] for c in ev.clauses], "case": case}
        return {"evidence": ev.as_dict(), "rule": rule, "new_pending": new_pending, "case": case}


def _ev(state) -> A.Evidence:
    return A.Evidence(**state["evidence"])


def n_responder(state: TurnState, config):
    tr, llm = _ctx(config)
    with tr.step("responder") as s:
        try:
            mood = (state.get("routing") or {}).get("sentiment", "calm")
            d = A.respond(llm, _ev(state), state["query"], state["history"], state["rule"], tr.calls, tr.run_id, mood)
        except GuardrailBlocked as exc:
            s["status"], s["summary"] = "warn", f"gateway guardrail '{exc.guardrail}' blocked the draft"
            return {"outcome": "blocked", "escalate_reason": f"output guardrail: {exc.rationale}"}
        except LLMError as exc:
            s["status"], s["error"] = "error", str(exc)
            return {"outcome": "error", "error": str(exc)}
        s["summary"] = preview(d["reply"], 160)
        return {"draft": d, "drafts": [], "revisions": 0}


def n_critique(state: TurnState, config):
    tr, llm = _ctx(config)
    n = state.get("revisions", 0) + 1
    with tr.step("critique", f"critique#{n}") as s:
        ev, draft = _ev(state), state["draft"]
        det = A.verify(draft["reply"], draft.get("citations", []), ev)
        try:
            crit = A.critique(llm, ev, state["query"], draft["reply"], n, tr.calls, tr.run_id)
        except LLMError as exc:
            s["status"], s["error"] = "error", str(exc)
            crit = {"claims": [], "groundedness": 0.0, "precision": 0.0, "completeness": 0.0, "policy_ok": False,
                    "issues": ["critic unavailable"]}
        ok = A.passes(crit, det)
        rec = {"n": n, "reply": draft["reply"], "citations": draft.get("citations", []),
               "asks_confirmation": draft.get("asks_confirmation", False), "crit": crit, "det_issues": det,
               "passed": ok, "score": round(A.score(crit, det), 3), "changes": draft.get("changes", [])}
        drafts = list(state.get("drafts") or []) + [rec]
        unsupported = sum(not c["supported"] for c in crit["claims"])
        s["summary"] = (f"g={crit['groundedness']:.2f} p={crit['precision']:.2f} c={crit['completeness']:.2f} "
                        f"policy={crit['policy_ok']} claims={len(crit['claims'])} unsupported={unsupported} "
                        f"code_issues={len(det)} → {'PASS' if ok else 'FAIL'}")
        s["detail"] = rec
        return {"crit": {**crit, "det_issues": det, "passed": ok}, "drafts": drafts}


def n_revise(state: TurnState, config):
    tr, llm = _ctx(config)
    n = state.get("revisions", 0) + 1
    with tr.step("revise", f"revise#{n}") as s:
        issues = list(state["crit"].get("det_issues", [])) + list(state["crit"].get("issues", []))
        if not issues:
            issues = ["Make every statement match the evidence exactly and answer only the question."]
        try:
            d = A.revise(llm, _ev(state), state["query"], state["draft"]["reply"], issues, state["rule"], n, tr.calls, tr.run_id)
        except GuardrailBlocked as exc:
            s["status"], s["summary"] = "warn", f"gateway guardrail '{exc.guardrail}' blocked the revision"
            return {"outcome": "blocked", "escalate_reason": f"output guardrail: {exc.rationale}", "revisions": n}
        except LLMError as exc:
            s["status"], s["error"] = "error", str(exc)
            return {"outcome": "error", "error": str(exc), "revisions": n}
        s["summary"] = "; ".join(d.get("changes", []))[:200] or preview(d["reply"], 120)
        return {"draft": d, "revisions": n}


def n_compose(state: TurnState, config):
    """Every workflow pattern except critique_loop: compose the reply from the evidence pack, graded by the same critic."""
    from kartify import experiments, patterns
    tr, llm = _ctx(config)
    pid = state.get("pattern") or "critique_loop"
    with tr.step("compose", f"compose:{pid}") as s:
        mood = (state.get("routing") or {}).get("sentiment", "calm")
        st = experiments.settings()
        ctx = patterns.Ctx(llm=llm, ev=_ev(state), query=state["query"], history=state["history"], rule=state["rule"],
                           mood=mood, intent=state.get("intent", ""), sink=tr.calls, run_id=tr.run_id,
                           params=experiments.params_for(pid, st), learn=st["learning_enabled"])
        try:
            res = patterns.run(pid, ctx)
        except GuardrailBlocked as exc:
            s["status"], s["summary"] = "warn", f"gateway guardrail '{exc.guardrail}' blocked the draft"
            return {"outcome": "blocked", "escalate_reason": f"output guardrail: {exc.rationale}", "pattern_steps": ctx.steps}
        meta = {"latency_s": res["latency_s"], "totals": res["totals"]}
        if res["error"] or not res["drafts"]:
            s["status"], s["error"] = "error", res["error"] or "no draft"
            return {"outcome": "error", "error": res["error"], "pattern_steps": ctx.steps, "pattern_meta": meta}
        s["summary"] = f"{patterns.PATTERNS[pid].name}: " + " → ".join(x["name"] for x in ctx.steps) + \
            f" · {'PASS' if res['crit']['passed'] else 'FAIL'}"
        s["detail"] = {"pattern": pid, "steps": ctx.steps}
        return {"draft": res["draft"], "drafts": res["drafts"], "crit": res["crit"], "revisions": res["revisions"],
                "pattern_steps": ctx.steps, "pattern_meta": meta}


def n_guard(state: TurnState, config):
    tr, llm = _ctx(config)
    with tr.step("guard") as s:
        draft = state["draft"]
        if not state["crit"].get("passed"):          # budget spent: keep the best draft if it is good enough
            best = max(state["drafts"], key=lambda r: r["score"])
            acceptable = (not best["det_issues"] and best["crit"]["policy_ok"] and best["crit"]["groundedness"] >= 0.9)
            if not acceptable:
                s["status"], s["summary"] = "warn", f"no draft passed after {state.get('revisions', 0)} revision(s)"
                return {"outcome": "low_quality", "escalate_reason": "quality checks failed after the revision budget"}
            draft = {"reply": best["reply"], "citations": best["citations"], "asks_confirmation": best["asks_confirmation"]}
            s["detail"]["best_of"] = best["n"]
        notes = []
        if A.repeating(draft["reply"], state["history"]):
            notes.append("reply repeats an earlier answer")
        if local_guard_on():
            try:
                g = A.guard(llm, draft["reply"], state["query"], state["history"], tr.calls, tr.run_id)
            except LLMError as exc:
                g = {"response_safety": "BLOCK", "conversation_health": "SAFE", "reason": f"guard unavailable: {exc}"}
            s["detail"]["guard"] = g
            if "BLOCK" in (g["response_safety"], g["conversation_health"]):
                s["status"], s["summary"] = "warn", f"BLOCK - {g['reason']}"
                return {"outcome": "blocked", "escalate_reason": f"output guard: {g['reason']}"}
            notes.append(f"local guard SAFE/{g['conversation_health']}")
        else:
            notes.append("output guardrail ran in the AI Gateway")
        s["summary"] = "; ".join(notes)
        return {"draft": draft, "outcome": "answered"}


def n_action(state: TurnState, config):
    tr, _ = _ctx(config)
    with tr.step("action") as s:
        pending = state.get("pending")
        if state["intent"] == "decline" or not pending:
            s["summary"] = "customer declined" if pending else "nothing pending"
            return {"outcome": "decline", "final_response": A.CANNED["decline"]}
        with tracking.span(f"tool.{pending['action']}", "TOOL", inputs={"pending": pending}) as sp:
            rec = A.execute_action(pending, state["cust_id"], state["order_id"], state["session_id"])
            sp.set_outputs(rec)
        s["summary"] = f"{pending['action']} → {rec['request_id']} ({rec['status']})"
        s["detail"] = rec
        return {"outcome": "action_done", "created": rec, "final_response": A.confirmation_text(rec, pending)}


def n_escalate(state: TurnState, config):
    tr, llm = _ctx(config)
    with tr.step("escalate") as s:
        why = state.get("escalate_reason") or "handover requested"
        order = store.fetch_order(state["order_id"], state["cust_id"])
        facts = store.order_facts(order) if order else []
        try:
            case = A.write_case(llm, facts, why, state["query"], state["history"], tr.calls, tr.run_id)
        except LLMError as exc:
            case = {"summary": f"{why}. Customer said: {state['query'][:200]}", "category": "other", "priority": "high",
                    "suggested_next_step": "Review the conversation and contact the customer."}
            s["status"], s["error"] = "warn", f"case writer unavailable: {exc}"
        ticket = store.create_ticket(state["cust_id"], state["order_id"], case["category"], case["priority"], case["summary"],
                                     case["suggested_next_step"], A.format_history(state["history"] + [
                                         {"user": state["query"], "assistant": "(handed over)"}], 20), state["session_id"])
        kind = "escalate" if state.get("outcome") not in ("low_quality", "blocked") else "quality"
        s["summary"] = f"{ticket['ticket_id']} · {case['category']} · {case['priority']} · {why}"
        s["detail"] = {**case, **ticket}
        return {"outcome": state.get("outcome") or "escalated", "case": ticket, "final_response": A.handoff_text(ticket, kind)}


def n_finalize(state: TurnState, config):
    tr, _ = _ctx(config)
    with tr.step("finalize") as s:
        outcome = state.get("outcome") or "error"
        if outcome == "answered":
            text, cites = state["draft"]["reply"], state["draft"].get("citations", [])
        elif state.get("final_response"):
            text, cites = state["final_response"], []
        else:
            text = A.CANNED.get(outcome, A.CANNED["error"]).format(order_id=state["order_id"],
                                                                  other=state.get("gate", {}).get("other", ""))
            cites = []
        pending = None
        if outcome == "answered" and state.get("new_pending") and state["draft"].get("asks_confirmation"):
            pending = state["new_pending"]
        ended = outcome in ("exit", "escalated", "low_quality", "blocked")
        s["summary"] = f"{outcome}" + (" · awaiting confirmation" if pending else "") + (" · chat ends" if ended else "")
        return {"outcome": outcome, "final_response": text, "citations": cites, "new_pending": pending, "ended": ended}


# ── routers ───────────────────────────────────────────────────────────────────────────────────────────────────
def r_after_gate(state):
    if state.get("outcome"):
        return "finalize"
    return "action" if state.get("intent") in ("confirm", "decline") else "router"


def r_after_router(state):
    if state.get("outcome"):
        return "finalize"
    if state.get("escalate_reason"):
        return "escalate"
    if state.get("intent") in ("confirm", "decline"):
        return "action"
    return "specialists"


def r_after_specialists(state):
    if state.get("outcome"):
        return "finalize"
    return "responder" if (state.get("pattern") or "critique_loop") == "critique_loop" else "compose"


def r_after_compose(state):
    if state.get("outcome") == "blocked":
        return "escalate"
    return "finalize" if state.get("outcome") else "guard"


def r_after_responder(state):
    if state.get("outcome") == "blocked":
        return "escalate"
    return "finalize" if state.get("outcome") else "critique"


def r_after_critique(state):
    if state["crit"]["passed"]:
        return "guard"
    return "revise" if state.get("revisions", 0) < C.MAX_REVISIONS else "guard"     # guard applies best-of


def r_after_revise(state):
    if state.get("outcome") == "blocked":
        return "escalate"
    return "finalize" if state.get("outcome") == "error" else "critique"


def r_after_guard(state):
    return "escalate" if state.get("outcome") in ("blocked", "low_quality") else "finalize"


def build_graph():
    g = StateGraph(TurnState)
    for name, fn in [("input_guard", n_input_guard), ("router", n_router), ("specialists", n_specialists),
                     ("responder", n_responder), ("compose", n_compose), ("critique", n_critique), ("revise", n_revise),
                     ("guard", n_guard),
                     ("action", n_action), ("escalate", n_escalate), ("finalize", n_finalize)]:
        g.add_node(name, fn)
    g.set_entry_point("input_guard")
    g.add_conditional_edges("input_guard", r_after_gate, ["finalize", "action", "router"])
    g.add_conditional_edges("router", r_after_router, ["finalize", "escalate", "action", "specialists"])
    g.add_conditional_edges("specialists", r_after_specialists, ["finalize", "responder", "compose"])
    g.add_conditional_edges("compose", r_after_compose, ["escalate", "finalize", "guard"])
    g.add_conditional_edges("responder", r_after_responder, ["escalate", "finalize", "critique"])
    g.add_conditional_edges("critique", r_after_critique, ["guard", "revise"])
    g.add_conditional_edges("revise", r_after_revise, ["escalate", "finalize", "critique"])
    g.add_conditional_edges("guard", r_after_guard, ["escalate", "finalize"])
    g.add_edge("action", "finalize")
    g.add_edge("escalate", "finalize")
    g.add_edge("finalize", END)
    return g.compile()


# Longest path: guard, router, specialists, responder, critique, (revise, critique) x MAX, guard, escalate, finalize
RECURSION_LIMIT = 8 + 2 * C.MAX_REVISIONS + 4
_GRAPH = None


def graph():
    global _GRAPH
    if _GRAPH is None:
        _GRAPH = build_graph()
    return _GRAPH


# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Session (memory across turns) + run_turn
# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
@dataclass
class Session:
    customer_id: str
    order_id: str
    source: str = "chat"                 # chat | scenario | cli
    session_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    history: list = field(default_factory=list)
    slots: dict = field(default_factory=dict)
    pending: dict | None = None
    ended: bool = False
    turns: list = field(default_factory=list)          # TurnTrace records
    results: list = field(default_factory=list)        # final states (for UI and scenario assertions)
    mlflow_run_id: str | None = None
    scenario: str = ""
    pattern: str = ""                    # workflow pattern; "" = assign from Admin (default pattern or A/B arm) on start
    arm: str = ""                        # A/B arm ("A" control, "B" treatment) when an experiment assigned the pattern
    experiment_id: str = ""
    assigned_why: str = ""
    compare: list = field(default_factory=list)        # patterns to run next to the primary on every turn, shown side by side
    started_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))

    def __post_init__(self):
        if not self.pattern:
            if self.source in ("chat", "cli", "ab-sim"):
                from kartify import experiments
                a = experiments.assign(self.session_id)
                self.pattern, self.arm, self.experiment_id, self.assigned_why = a["pattern"], a["arm"], a["experiment_id"], a["why"]
            else:                        # scenarios and evaluation measure the default graph unless told otherwise
                self.pattern, self.assigned_why = "critique_loop", "fixed for " + self.source

    def start_run(self):
        if self.mlflow_run_id or not tracking.enabled():
            return
        from kartify import prompts
        info = describe()
        self.mlflow_run_id = tracking.start_run(
            f"{self.source}-{self.session_id}-{self.customer_id}-{self.order_id}",
            params={"llm_mode": info["mode"], "guardrails": info["guardrails"], "max_revisions": C.MAX_REVISIONS,
                    "quality_threshold": C.QUALITY_THRESHOLD, "auto_approve_limit": C.AUTO_APPROVE_LIMIT,
                    "store_date": C.STORE_DATE.isoformat(), "policy_top_k": C.POLICY_TOP_K,
                    "prompt_version": prompts.PROMPT_VERSION, "retriever": "bm25-clauses-v2", "pattern": self.pattern,
                    "endpoints": ",".join(C.ENDPOINTS.values()) if info["mode"] == "gateway" else "-"},
            tags={"source": self.source, "customer_id": self.customer_id, "order_id": self.order_id,
                  "session_id": self.session_id, "pattern": self.pattern,
                  **({"ab_experiment": self.experiment_id, "ab_arm": self.arm} if self.arm else {}),
                  **({"scenario": self.scenario} if self.scenario else {})})

    def close(self):
        if self.mlflow_run_id:
            outs = [t["outcome"] for t in self.turns]
            tracking.set_run_tags(self.mlflow_run_id, {"outcomes": ",".join(outs), "ended": self.ended})
            tracking.log_dict(self.mlflow_run_id, {"history": self.history, "turns": self.turns}, "session_transcript.json")
            tracking.end_run(self.mlflow_run_id)


def run_turn(session: Session, query: str, on_step=None) -> tuple[dict, TurnTrace]:
    session.start_run()
    trace = TurnTrace(run_id=uuid.uuid4().hex[:10], session_id=session.session_id, customer_id=session.customer_id,
                      order_id=session.order_id, query=query, pattern=session.pattern or "critique_loop")
    log.info("turn start session=%s customer=%s order=%s mode=%s query=%r", session.session_id, session.customer_id,
             session.order_id, mode(), preview(query, 120), extra={"run_id": trace.run_id})
    state: TurnState = {"query": query, "cust_id": session.customer_id, "order_id": session.order_id,
                        "session_id": session.session_id, "history": list(session.history), "slots": dict(session.slots),
                        "pending": session.pending, "revisions": 0, "drafts": [], "outcome": "",
                        "pattern": session.pattern or "critique_loop"}
    final: dict[str, Any] = dict(state)
    with tracking.span("kartify_turn", "AGENT", inputs={"query": query, "customer_id": session.customer_id,
                                                         "order_id": session.order_id}, run_id=session.mlflow_run_id) as root:
        trace.mlflow_trace_id = root.trace_id
        tracking.update_trace(session_id=session.session_id, user=session.customer_id, request_preview=query[:200])
        try:
            for update in graph().stream(state, config={"recursion_limit": RECURSION_LIMIT,
                                                        "configurable": {"trace": trace, "llm": LLM()}},
                                         stream_mode="updates"):
                for node, delta in update.items():
                    final.update(delta or {})
                    if on_step:
                        on_step(node, trace)
        except Exception as exc:                                     # never crash the UI
            log.exception("turn failed", extra={"run_id": trace.run_id})
            trace.steps.append({"node": "graph", "kind": "graph", "status": "error", "summary": "", "duration_s": 0.0,
                                "start_s": 0.0, "call_ids": [], "error": f"{type(exc).__name__}: {exc}", "detail": {}})
            final.update(outcome="error", final_response=A.CANNED["error"], ended=False, citations=[])
        trace.duration_s = round(time.perf_counter() - trace._t0, 2)
        trace.outcome = final.get("outcome", "")
        trace.final_response = final.get("final_response", "")
        root.set_outputs({"response": trace.final_response, "outcome": trace.outcome, "citations": final.get("citations", [])})
        tracking.update_trace(tags={"outcome": trace.outcome, "intent": final.get("intent", ""), "source": session.source,
                                    "customer_id": session.customer_id, "order_id": session.order_id,
                                    "revisions": final.get("revisions", 0), "llm_mode": mode(), "pattern": trace.pattern,
                                    **({"ab_experiment": session.experiment_id, "ab_arm": session.arm} if session.arm else {}),
                                    **({"scenario": session.scenario} if session.scenario else {})},
                              response_preview=trace.final_response[:200])

    # ── memory ──
    session.history.append({"user": query, "assistant": trace.final_response})
    r = final.get("routing") or {}
    for k in ("reason", "item_opened", "wants"):
        if r.get(k) not in (None, "unknown", "none"):
            session.slots[k] = r[k]
    session.pending = final.get("new_pending") if final.get("outcome") == "answered" else None
    session.ended = bool(final.get("ended"))
    rec = trace.record()
    session.turns.append(rec)
    session.results.append({k: final.get(k) for k in ("outcome", "intent", "routing", "evidence", "drafts", "citations",
                                                     "created", "case", "final_response", "new_pending", "revisions",
                                                     "rule", "pattern", "pattern_steps")})
    _log_turn(session, trace, final)
    _record_primary(session, trace, final)
    if session.source in ("chat", "cli"):
        from kartify import history
        history.save_turn(session)
    return final, trace


# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Workflow comparisons, A/B records and shadow runs
# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
COMPOSED = ("responder", "critique", "revise", "compose")


def composed(res: dict) -> bool:
    """True when the turn's reply was written by a pattern (not by a guard, an action or a canned answer)."""
    return bool(res.get("evidence") and res.get("drafts"))


def _record_primary(session: Session, trace: TurnTrace, final: dict):
    if session.source not in ("chat", "cli", "ab-sim") or not composed(final):
        return
    from kartify import experiments, patterns
    steps = [s for s in trace.steps if s["kind"] in COMPOSED]
    calls = [c for c in trace.calls if any(c.call_id in s["call_ids"] for s in steps)]
    if trace.pattern == "critique_loop":
        psteps = [{"name": s["node"], "kind": "grade" if s["kind"] == "critique" else "llm", "summary": s["summary"]} for s in steps]
    else:
        psteps = final.get("pattern_steps") or []
    res = {"draft": final.get("draft") or {}, "drafts": final.get("drafts") or [], "crit": final.get("crit") or {},
           "revisions": final.get("revisions", 0), "steps": psteps, "latency_s": round(sum(s["duration_s"] for s in steps), 2),
           "totals": patterns.totals(calls), "error": ""}
    d = (final.get("evidence") or {}).get("decision") or {}
    experiments.record_run(session_id=session.session_id, turn_index=len(session.turns) - 1, turn_run_id=trace.run_id,
                           source=session.source, customer_id=session.customer_id, order_id=session.order_id, query=trace.query,
                           intent=final.get("intent", ""), decision=d.get("outcome", ""), pattern=trace.pattern,
                           role="ab" if session.arm else "primary", result=res, arm=session.arm,
                           experiment_id=session.experiment_id, outcome=trace.outcome)


def run_alternatives(session: Session, turn_index: int, pattern_ids: list[str], role: str = "compare",
                     on_done=None) -> list[dict]:
    """Run other patterns on a finished turn's evidence pack (no side effects: no tickets, no requests), grade them with
    the same critic, and record them. Patterns run in parallel; each gets its own MLflow trace in the session run."""
    from concurrent.futures import ThreadPoolExecutor

    from kartify import experiments, patterns
    res, rec = session.results[turn_index], session.turns[turn_index]
    if not composed(res):
        return []
    ev = A.Evidence(**res["evidence"])
    st = experiments.settings()
    mood = (res.get("routing") or {}).get("sentiment", "calm")
    d = (res.get("evidence") or {}).get("decision") or {}

    def one(pid: str) -> dict:
        sink: list = []
        ctx = patterns.Ctx(llm=LLM(), ev=ev, query=rec["query"], history=session.history[:turn_index], rule=res.get("rule") or "",
                           mood=mood, intent=res.get("intent") or "", sink=sink, run_id=rec["run_id"],
                           params=experiments.params_for(pid, st), learn=st["learning_enabled"] and role != "shadow")
        with tracking.span(f"kartify_{role}", "AGENT", inputs={"query": rec["query"], "pattern": pid},
                           run_id=session.mlflow_run_id):
            tracking.update_trace(session_id=session.session_id, user=session.customer_id,
                                  tags={"source": f"{session.source}-{role}", "pattern": pid, "turn_run_id": rec["run_id"]})
            try:
                out = patterns.run(pid, ctx)
            except GuardrailBlocked as exc:
                out = {"pattern": pid, "draft": {}, "drafts": [], "crit": {}, "revisions": 0, "steps": ctx.steps,
                       "latency_s": 0.0, "totals": patterns.totals(sink), "error": f"guardrail {exc.guardrail} blocked it"}
        out["id"] = experiments.record_run(
            session_id=session.session_id, turn_index=turn_index, turn_run_id=rec["run_id"], source=session.source,
            customer_id=session.customer_id, order_id=session.order_id, query=rec["query"], intent=res.get("intent") or "",
            decision=d.get("outcome", ""), pattern=pid, role=role, result=out)
        return out

    todo = [p for p in pattern_ids if p in patterns.PATTERNS and p != rec.get("pattern")]
    if not todo:
        return []
    from concurrent.futures import as_completed
    results = {}
    with ThreadPoolExecutor(max_workers=min(3, len(todo))) as pool:
        futs = {pool.submit(one, pid): pid for pid in todo}
        for f in as_completed(futs):            # on_done runs HERE, in the caller's thread (Streamlit can draw from it)
            results[futs[f]] = f.result()
            if on_done:
                on_done(futs[f], results[futs[f]])
    return [results[p] for p in todo]


def shadow_in_background(session: Session, turn_index: int) -> list[str]:
    """Admin's shadow test: the customer gets the primary's answer at once; the shadow patterns run afterwards on the same
    evidence and their results appear on the Admin page. Sampled by shadow_sample_pct."""
    import hashlib
    import threading

    from kartify import experiments
    st = experiments.settings()
    if not (st["shadow_enabled"] and st["shadow_patterns"]) or session.source != "chat":
        return []
    if int(hashlib.sha256(f"{session.session_id}:{turn_index}".encode()).hexdigest()[:4], 16) % 100 >= st["shadow_sample_pct"]:
        return []
    todo = [p for p in st["shadow_patterns"] if p != session.pattern and p not in session.compare]
    if todo and composed(session.results[turn_index]):
        threading.Thread(target=run_alternatives, args=(session, turn_index, todo, "shadow"), daemon=True).start()
        return todo
    return []


def _log_turn(session: Session, trace: TurnTrace, final: dict):
    """Session-run metrics (step = turn number) + assessments on the turn's trace."""
    if not tracking.enabled():
        return
    drafts = final.get("drafts") or []
    t = trace.totals()
    last = drafts[-1] if drafts else None
    metrics = {"latency_s": trace.duration_s, "llm_calls": t["llm_calls"], "input_tokens": t["input_tokens"],
               "output_tokens": t["output_tokens"], "revisions": final.get("revisions", 0),
               "answered": 1.0 if trace.outcome == "answered" else 0.0,
               "escalated": 1.0 if trace.outcome in ("escalated", "low_quality", "blocked") else 0.0}
    if last:
        metrics.update(groundedness=last["crit"]["groundedness"], precision=last["crit"]["precision"],
                       completeness=last["crit"]["completeness"], first_draft_passed=1.0 if drafts[0]["passed"] else 0.0)
    tracking.log_metrics(session.mlflow_run_id, metrics, step=len(session.turns))
    tracking.flush()
    tid = trace.mlflow_trace_id
    if last and tid:
        for k in ("groundedness", "precision", "completeness"):
            tracking.log_feedback(tid, k, float(last["crit"][k]), "LLM_JUDGE", "kartify-critic",
                                  "; ".join(last["crit"]["issues"])[:500] or None)
        tracking.log_feedback(tid, "policy_ok", bool(last["crit"]["policy_ok"]), "LLM_JUDGE", "kartify-critic")
        tracking.log_feedback(tid, "deterministic_checks_passed", not last["det_issues"], "CODE", "kartify-verifier",
                              "; ".join(last["det_issues"])[:500] or None)
        tracking.log_feedback(tid, "first_draft_passed", bool(drafts[0]["passed"]), "CODE", "kartify-critique-loop")
    if tid:
        tracking.log_feedback(tid, "outcome", trace.outcome, "CODE", "kartify-graph")
