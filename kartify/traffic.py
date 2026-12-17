"""Simulated traffic for A/B tests, offline comparisons and Optuna tuning.

    cases()                    single-question customers from the scenario catalogue (customer, order, question)
    simulate_ab(n)             n new chat sessions through the A/B assignment, as real chats would be
    prepare(case_ids)          run each question once to get its evidence pack (router + policy engine + retrieval)
    compare_offline(...)       every chosen pattern on every prepared case, graded by the same critic

Tickets and requests that simulated customers would open go to a sandbox database, never to the Support desk.
"""
from __future__ import annotations

import random
import tempfile
from pathlib import Path

from kartify import agents as A, store
from kartify.logging_setup import get_logger

log = get_logger("kartify.traffic")
SANDBOX_DB = Path(tempfile.gettempdir()) / "kartify-sim-ops.db"


def cases() -> list[dict]:
    from scenarios.catalog import SCENARIOS
    return [{"id": s.id, "title": s.title, "customer": s.customer, "order": s.order, "question": s.turns[0]}
            for s in SCENARIOS if s.turns and len(s.turns) == 1]


def simulate_ab(n: int, case_ids: list[str] | None = None, seed: int | None = None, on_done=None, workers: int = 1,
                shadow: list[str] | None = None) -> list[dict]:
    """New sessions, each assigned by the running experiment (or the default pattern), one question each. `shadow`
    patterns also run on every answered turn, as the Admin page's shadow test would."""
    from kartify.graph import Session, composed, run_alternatives, run_turn
    pool = [c for c in cases() if not case_ids or c["id"] in case_ids]
    rng = random.Random(seed)
    picks = [rng.choice(pool) for _ in range(n)]

    def one(i: int) -> dict:
        c = picks[i]
        with store.sandbox(SANDBOX_DB):
            s = Session(c["customer"], c["order"], source="ab-sim")
            final, trace = run_turn(s, c["question"])
            if shadow and composed(s.results[0]):
                run_alternatives(s, 0, shadow, "shadow")
            s.close()
        return {"case": c["id"], "session": s.session_id, "pattern": s.pattern, "arm": s.arm, "outcome": trace.outcome,
                "passed": bool((final.get("crit") or {}).get("passed")), "seconds": trace.duration_s}

    return _pooled(one, list(range(n)), workers, on_done)


def prepare(case_ids: list[str] | None = None, on_done=None) -> list[dict]:
    """The evidence pack of each case, made once by the real graph (cheapest pattern), reused by every pattern after."""
    from kartify.graph import Session, composed, run_turn
    out = []
    with store.sandbox(SANDBOX_DB):
        for c in [c for c in cases() if not case_ids or c["id"] in case_ids]:
            s = Session(c["customer"], c["order"], source="eval", pattern="single_pass")
            run_turn(s, c["question"])
            res = s.results[0]
            if composed(res):
                out.append({**c, "evidence": res["evidence"], "rule": res.get("rule") or "", "intent": res.get("intent") or "",
                            "mood": (res.get("routing") or {}).get("sentiment", "calm"), "session_id": s.session_id,
                            "turn_run_id": s.turns[0]["run_id"]})
            s.close()
            if on_done:
                on_done(c, composed(res))
    return out


def run_pattern_on_case(pid: str, case: dict, params: dict | None = None, role: str = "eval", record: bool = True,
                        learn: bool = False) -> dict:
    from kartify import experiments, patterns
    from kartify.llm import LLM, GuardrailBlocked
    ctx = patterns.Ctx(llm=LLM(), ev=A.Evidence(**case["evidence"]), query=case["question"], history=[], rule=case["rule"],
                       mood=case["mood"], intent=case["intent"], sink=[], run_id=case["turn_run_id"],
                       params=params if params is not None else experiments.params_for(pid), learn=learn)
    try:
        out = patterns.run(pid, ctx)
    except GuardrailBlocked as exc:
        out = {"pattern": pid, "draft": {}, "drafts": [], "crit": {}, "steps": ctx.steps, "latency_s": 0.0,
               "totals": patterns.totals(ctx.sink), "error": f"guardrail {exc.guardrail} blocked it"}
    if record:
        d = (case["evidence"].get("decision") or {})
        experiments.record_run(session_id=case["session_id"], turn_index=0, turn_run_id=case["turn_run_id"], source="offline",
                               customer_id=case["customer"], order_id=case["order"], query=case["question"],
                               intent=case["intent"], decision=d.get("outcome", ""), pattern=pid, role=role, result=out)
    return out


def compare_offline(pattern_ids: list[str], prepared: list[dict], on_done=None, learn: bool = True) -> list[dict]:
    """Learning patterns learn here as they would in production (Voyager adds skills, Reflexion lessons)."""
    jobs = [(pid, c) for c in prepared for pid in pattern_ids]

    def one(job):
        pid, c = job
        return run_pattern_on_case(pid, c, learn=learn)

    outs = _pooled(one, jobs, 3, (lambda job, out: on_done(job[0], job[1], out)) if on_done else None, key_is_item=True)
    return [{"pattern": pid, "case": c["id"], "passed": bool(o["crit"].get("passed")), "error": o["error"]}
            for (pid, c), o in zip(jobs, outs)]


def _pooled(fn, items: list, workers: int, on_done=None, key_is_item: bool = False) -> list:
    """Run fn over items in a thread pool; on_done(index or item, result) runs in the CALLER's thread as each finishes,
    so a Streamlit page can draw progress (Streamlit refuses calls from worker threads)."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    out: list = [None] * len(items)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = {ex.submit(fn, it): i for i, it in enumerate(items)}
        for f in as_completed(futs):
            i = futs[f]
            out[i] = f.result()
            if on_done:
                on_done(items[i] if key_is_item else i, out[i])
    return out


def pairwise_judge(case_query: str, evidence: dict, a: str, b: str) -> dict:
    """An LLM judge picks the better of two replies; both orders are asked, to cancel position bias."""
    from kartify import prompts as P
    from kartify.llm import LLM
    ev = A.Evidence(**evidence)
    vars_ = {"facts": ev.facts_text(), "decision": ev.decision_text(), "clauses": ev.clauses_text(),
             "requests": ev.requests_text() + ev.case_text(), "query": case_query}
    llm, sink = LLM(), []
    one = llm.call("critic", "pairwise", "judge", P.get("kartify-pairwise").format(a=a, b=b, **vars_), P.PAIRWISE_SCHEMA,
                   "pairwise", sink).parsed
    two = llm.call("critic", "pairwise", "judge", P.get("kartify-pairwise").format(a=b, b=a, **vars_), P.PAIRWISE_SCHEMA,
                   "pairwise", sink).parsed
    flip = {"A": "B", "B": "A", "tie": "tie"}[two["winner"]]
    winner = one["winner"] if one["winner"] == flip else "tie"
    return {"winner": winner, "first": one, "second_flipped": flip, "reason": one["reason"] if winner != "tie" else
            f"the judge disagreed with itself when the order was swapped ({one['winner']} vs {flip})"}
