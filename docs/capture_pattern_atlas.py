"""Capture real runs of every workflow pattern on every golden question, for the pattern pages (docs/patterns/).

    .venv/bin/python docs/capture_pattern_atlas.py            # needs model access (OPENAI_API_KEY or the Codex CLI)
    .venv/bin/python docs/build_pattern_docs.py               # then build the pages from the capture

What it records, into docs/patterns/atlas.json (committed, so the pages build on a fresh clone without a model):
  * each golden question (the single-question scenarios of scenarios/catalog.py) run once through the real graph,
    with every node before `compose`: guards, router, specialists. Questions the graph answers without composing
    (privacy, injection, hand-over) are kept too: they show where patterns do NOT run;
  * every pattern on every question that reaches `compose`, from the same evidence pack, with each step, each graded
    draft and each model call (prompt, response, tokens, seconds);
  * the learning patterns (Reflexion, Voyager, skill builder) twice over the questions: a cold pass from an empty
    memory and a warm pass that uses what the first pass learned, plus the memory they ended with.

Simulated customers only; tickets and memories go to a temporary database, never to your Support desk.
"""
from __future__ import annotations

import contextvars
import json
import os
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("KARTIFY_LOG_LEVEL", "WARNING")
OUT = ROOT / "docs" / "patterns" / "atlas.json"
SANDBOX = Path(tempfile.gettempdir()) / "kartify-atlas-ops.db"
PROMPT_TAIL, RESPONSE_MAX = 6000, 4000


def _call_rec(c) -> dict:
    return {"role": c.role, "node": c.node, "purpose": c.purpose, "model": c.model, "endpoint": c.endpoint or c.mode,
            "schema": c.schema_name, "secs": round(c.duration_s, 2), "ok": c.ok, "guardrail": c.guardrail,
            "tin": int(c.usage.get("input_tokens", 0)), "tout": int(c.usage.get("output_tokens", 0)),
            "prompt": c.prompt[-PROMPT_TAIL:], "response": (c.response_text or c.error or "")[:RESPONSE_MAX]}


def _turn_rec(s, trace) -> dict:
    calls = {c.call_id: c for c in trace.calls}
    return {"outcome": trace.outcome, "reply": trace.final_response, "secs": round(trace.duration_s, 2),
            "steps": [{"node": st["kind"], "label": st["node"], "status": st["status"], "start": st.get("start_s", 0),
                       "dur": st["duration_s"], "summary": (st["error"] or st["summary"])[:400],
                       "calls": [_call_rec(calls[i]) for i in st["call_ids"] if i in calls]} for st in trace.steps]}


def prepare_cases(say) -> list[dict]:
    from kartify import store, traffic
    from kartify.graph import Session, composed, run_turn
    out = []
    with store.sandbox(SANDBOX):
        for c in traffic.cases():
            s = Session(c["customer"], c["order"], source="eval", pattern="single_pass")
            final, trace = run_turn(s, c["question"])
            res = s.results[0]
            ok = composed(res)
            rec = {**c, "composed": ok, "turn": _turn_rec(s, trace), "intent": res.get("intent") or "",
                   "rule": res.get("rule") or "", "mood": (res.get("routing") or {}).get("sentiment", "calm"),
                   "decision": ((res.get("evidence") or {}).get("decision") or {}).get("outcome", ""),
                   "evidence": res.get("evidence") if ok else None, "turn_run_id": s.turns[0]["run_id"]}
            s.close()
            out.append(rec)
            say(f"case {'✅ composes' if ok else '⏭️ ' + trace.outcome:<22} {c['id']}")
    return out


def run_one(pid: str, case: dict, learn: bool) -> dict:
    from kartify import agents as A, experiments, patterns
    from kartify.llm import LLM, GuardrailBlocked
    ctx = patterns.Ctx(llm=LLM(), ev=A.Evidence(**case["evidence"]), query=case["question"], history=[], rule=case["rule"],
                       mood=case["mood"], intent=case["intent"], sink=[], run_id=case["turn_run_id"],
                       params=experiments.params_for(pid), learn=learn)
    try:
        out = patterns.run(pid, ctx)
    except GuardrailBlocked as exc:
        out = {"draft": {}, "drafts": [], "crit": {}, "steps": ctx.steps, "latency_s": 0.0, "totals": patterns.totals(ctx.sink),
               "error": f"guardrail {exc.guardrail} blocked it", "revisions": 0}
    crit = out.get("crit") or {}
    q = experiments.quality(crit, (out.get("drafts") or [None])[-1]) if crit else None
    tot = out.get("totals") or {}
    return {"pattern": pid, "case": case["id"], "params": ctx.params, "reply": (out.get("draft") or {}).get("reply", ""),
            "passed": bool(crit.get("passed")), "quality": q, "error": out.get("error", ""),
            "scores": {k: crit.get(k) for k in ("groundedness", "precision", "completeness", "policy_ok")},
            "issues": list(crit.get("issues") or []), "det_issues": list(crit.get("det_issues") or []),
            "latency_s": out.get("latency_s", 0.0), "revisions": out.get("revisions", 0),
            "llm_calls": tot.get("llm_calls", 0), "tin": tot.get("input_tokens", 0), "tout": tot.get("output_tokens", 0),
            "cost_usd": experiments.cost_usd(tot.get("input_tokens", 0), tot.get("output_tokens", 0)),
            "steps": json.loads(json.dumps(out.get("steps") or [], default=str)),
            "drafts": [{"reply": d.get("reply", ""), "passed": d.get("passed"), "score": d.get("score"),
                        "scores": {k: (d.get("crit") or {}).get(k) for k in ("groundedness", "precision", "completeness", "policy_ok")},
                        "issues": list((d.get("crit") or {}).get("issues") or []), "det_issues": list(d.get("det_issues") or [])}
                       for d in out.get("drafts") or []],
            "calls": [_call_rec(c) for c in ctx.sink]}


def main() -> int:
    from kartify import llm, patterns, store
    if llm.mode() == "none":
        print("No model access: set OPENAI_API_KEY or sign in to the Codex CLI.")
        return 1
    SANDBOX.unlink(missing_ok=True)
    t0 = time.time()

    def say(m):
        print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)

    say(f"model route: {llm.describe()['mode']}")
    cases = prepare_cases(say)
    todo = [c for c in cases if c["composed"]]

    def lane(pid: str) -> list[dict]:
        """One pattern over every question, in order; learning patterns go round twice (cold, then warm)."""
        rows = []
        with store.sandbox(SANDBOX):
            for rnd in (("cold", "warm") if patterns.PATTERNS[pid].learns else ("only",)):
                for c in todo:
                    r = run_one(pid, c, learn=True)
                    r["pass"] = rnd
                    rows.append(r)
                    say(f"{'✅' if r['passed'] else '❌'} {pid:<26} {rnd:<5} {c['id']:<24} {r['latency_s']:5.1f}s "
                        f"{r['llm_calls']} calls" + (f" ERROR {r['error'][:80]}" if r["error"] else ""))
        return rows

    runs: list[dict] = []
    with ThreadPoolExecutor(max_workers=int(os.getenv("ATLAS_WORKERS", "5"))) as ex:
        futs = [ex.submit(contextvars.copy_context().run, lane, pid) for pid in patterns.ORDER]
        for f in as_completed(futs):
            runs.extend(f.result())
    with store.sandbox(SANDBOX):
        memory = [{k: m[k] for k in ("id", "kind", "intent", "decision", "name", "content", "uses", "successes")}
                  for m in patterns.memories()]
    meta = llm.describe()
    data = {"captured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model": meta.get("model") or os.getenv("KARTIFY_OPENAI_MODEL", ""), "route": meta.get("mode", ""),
            "cases": [{k: v for k, v in c.items()} for c in cases], "runs": runs, "memory": memory}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, indent=1, default=str))
    say(f"wrote {OUT.relative_to(ROOT)}: {len(cases)} questions ({len(todo)} compose), {len(runs)} pattern runs, "
        f"{len(memory)} memories, {OUT.stat().st_size // 1024} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
