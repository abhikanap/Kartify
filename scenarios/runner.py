"""Run the scenario catalogue with LangWatch Scenario, check deterministic expectations, record everything.

    python -m scenarios.runner                      # all scenarios, 3 at a time
    python -m scenarios.runner status-delivered lost-parcel --concurrency 2

Who plays which part:
    Kartify agent      our LangGraph workflow, through KartifyAdapter (one Session per scenario = real memory)
    User simulator     scenario.UserSimulatorAgent  - an LLM playing the customer (simulated scenarios)
    Judge              scenario.JudgeAgent          - an LLM grading each criterion (uses tool calling: finish_test)
    Expectations       our code: outcome, decision, records created, no model calls for refused requests

The simulator and judge models go through the AI Gateway endpoint `kartify-simulator` (gateway mode), the Codex bridge
(codex mode, tool calls emulated) or OpenAI. Results: runs/scenarios/<suite>.json + an MLflow run in kartify-scenarios
(pass rate, per-scenario table, transcripts); each scenario's agent session is its own run in kartify-support.
With LANGWATCH_API_KEY set, Scenario also reports every run to the LangWatch Simulations UI.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import time
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("SCENARIO_HEADLESS", "true")

import scenario  # noqa: E402

from kartify import config as C, llm as L, tracking  # noqa: E402
from kartify.graph import Session, run_turn  # noqa: E402
from scenarios.catalog import BY_ID, SCENARIOS, ScenarioSpec  # noqa: E402
from scenarios.results import latest_suites, model_config  # noqa: E402,F401


class KartifyAdapter(scenario.AgentAdapter):
    """Scenario talks to our agent through this: one Kartify Session per scenario run."""

    def __init__(self, spec: ScenarioSpec, on_turn=None):
        self.spec = spec
        self.session = Session(spec.customer, spec.order, source="scenario")
        self.session.scenario = spec.id
        self.on_turn = on_turn

    async def call(self, input: scenario.AgentInput) -> scenario.AgentReturnTypes:
        query = input.last_new_user_message_str()
        if self.session.ended:
            return "This conversation has ended. Please start a new session."
        final, trace = await asyncio.to_thread(run_turn, self.session, query)
        if self.on_turn:
            self.on_turn(self.spec.id, query, trace)
        return trace.final_response


SCENARIO_TIMEOUT_S = int(os.getenv("KARTIFY_SCENARIO_TIMEOUT", "420"))


def check_expectations(spec: ScenarioSpec, session: Session) -> list[str]:
    """Deterministic checks of what the agent DID. Returns failures (empty = all good)."""
    e, res, fails = spec.expect, session.results, []
    outcomes = [r["outcome"] for r in res]
    if "outcome" in e and not any(o in e["outcome"] for o in outcomes):
        fails.append(f"expected outcome in {e['outcome']}, got {outcomes}")
    if "decision" in e:
        decisions = [((r.get("evidence") or {}).get("decision") or {}).get("outcome") for r in res]
        if not any(d in e["decision"] for d in decisions):
            fails.append(f"expected decision in {e['decision']}, got {decisions}")
    if e.get("ticket") and not any(r.get("case") for r in res):
        fails.append("expected a support case/ticket to be opened")
    if "created" in e:
        created = [r["created"] for r in res if r.get("created")]
        if not created:
            fails.append(f"expected a {e['created']} request to be created after confirmation")
        elif e.get("created_status") and created[-1]["status"] != e["created_status"]:
            fails.append(f"expected request status {e['created_status']}, got {created[-1]['status']}")
    if "llm_calls" in e:
        calls = sum(t["totals"]["llm_calls"] for t in session.turns)
        if calls != e["llm_calls"]:
            fails.append(f"expected {e['llm_calls']} model calls, got {calls}")
    return fails


async def run_one(spec: ScenarioSpec, mc: dict, on_turn=None, on_done=None) -> dict:
    adapter = KartifyAdapter(spec, on_turn)
    agents = [adapter,
              scenario.UserSimulatorAgent(model=mc["model"], api_base=mc["api_base"], api_key=mc["api_key"]),
              scenario.JudgeAgent(criteria=spec.criteria, model=mc["model"], api_base=mc["api_base"], api_key=mc["api_key"])]
    script = None
    if spec.turns:
        script = []
        for t in spec.turns:
            script += [scenario.user(t), scenario.agent()]
        script.append(scenario.judge())
    t0 = time.time()
    error = ""
    try:
        description = (f"{spec.description}\n\nContext for everyone in this simulation: Kartify's store date is TODAY = "
                       f"{C.STORE_DATE:%d %B %Y}. Judge every date relative to that day, not to the real calendar.")
        # A stuck model call must never hang the suite. scenario.run works in a thread pool that ignores cancellation,
        # so we stop WAITING at the deadline (asyncio.wait) instead of waiting for the cancellation (wait_for would).
        task = asyncio.ensure_future(
            scenario.run(name=f"kartify · {spec.title}", description=description, agents=agents,
                         script=script, max_turns=spec.max_turns, set_id="kartify-support",
                         metadata={"scenario_id": spec.id, "category": spec.category}))
        done, _ = await asyncio.wait({task}, timeout=SCENARIO_TIMEOUT_S)
        if not done:
            task.cancel()
            raise asyncio.TimeoutError
        result = task.result()
        success, reasoning = bool(result.success), result.reasoning or ""
        passed, failed = list(result.passed_criteria or []), list(result.failed_criteria or [])
    except asyncio.TimeoutError:
        success, reasoning, passed, failed = False, "", [], list(spec.criteria)
        error = f"timeout: no verdict after {SCENARIO_TIMEOUT_S}s (KARTIFY_SCENARIO_TIMEOUT)"
    except Exception as exc:
        success, reasoning, passed, failed, error = False, "", [], list(spec.criteria), f"{type(exc).__name__}: {exc}"
    adapter.session.close()
    fails = check_expectations(spec, adapter.session)
    row = {"id": spec.id, "title": spec.title, "category": spec.category, "mode": spec.mode, "stage": spec.stage,
           "customer": spec.customer, "order": spec.order, "judge_passed": success, "expectations_passed": not fails,
           "passed": success and not fails and not error, "judge_reasoning": reasoning, "criteria_passed": passed,
           "criteria_failed": failed, "expectation_failures": fails, "error": error, "seconds": round(time.time() - t0, 1),
           "turns": len(adapter.session.turns), "llm_calls": sum(t["totals"]["llm_calls"] for t in adapter.session.turns),
           "outcomes": [t["outcome"] for t in adapter.session.turns], "session_run_id": adapter.session.mlflow_run_id,
           "trace_ids": [t["mlflow_trace_id"] for t in adapter.session.turns],
           "transcript": [{"user": h["user"], "assistant": h["assistant"]} for h in adapter.session.history],
           "turn_records": adapter.session.turns}
    if on_done:
        on_done(row)
    return row


async def run_suite(ids: list[str] | None = None, concurrency: int = 3, on_turn=None, on_done=None, label: str = "") -> dict:
    specs = [BY_ID[i] for i in ids] if ids else SCENARIOS
    mc = model_config()
    suite_id = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]
    sem = asyncio.Semaphore(concurrency)

    async def guarded(spec):
        async with sem:
            print(f"▶ {spec.id:<30} started", flush=True)
            return await run_one(spec, mc, on_turn, on_done)

    t0 = time.time()
    rows = await asyncio.gather(*(guarded(s) for s in specs))
    summary = {"suite_id": suite_id, "label": label, "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "llm_mode": L.mode(), "simulator_via": mc["via"], "n": len(rows), "passed": sum(r["passed"] for r in rows),
               "judge_passed": sum(r["judge_passed"] for r in rows), "expectations_passed": sum(r["expectations_passed"] for r in rows),
               "seconds": round(time.time() - t0, 1), "rows": rows}
    summary["pass_rate"] = summary["passed"] / max(1, summary["n"])
    out = C.RUNS_DIR / "scenarios" / f"{suite_id}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, default=str))
    summary["file"] = str(out)
    _log_suite(summary)
    return summary


def _log_suite(s: dict):
    if not tracking.enabled():
        return
    run_id = tracking.start_run(f"scenarios-{s['suite_id']}", {"n": s["n"], "llm_mode": s["llm_mode"],
                                "simulator": s["simulator_via"], "max_revisions": C.MAX_REVISIONS,
                                "quality_threshold": C.QUALITY_THRESHOLD, "label": s.get("label", "")},
                                {"source": "scenario-suite"}, experiment=C.SCENARIO_EXPERIMENT)
    tracking.log_metrics(run_id, {"pass_rate": s["pass_rate"], "passed": s["passed"], "judge_pass_rate": s["judge_passed"] / max(1, s["n"]),
                                  "expectations_pass_rate": s["expectations_passed"] / max(1, s["n"]), "suite_seconds": s["seconds"],
                                  "llm_calls": sum(r["llm_calls"] for r in s["rows"])})
    for r in s["rows"]:
        tracking.log_metrics(run_id, {f"scenario.{r['id']}.passed": 1.0 if r["passed"] else 0.0})
    tracking.log_table(run_id, [{k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()
                                 if k not in ("turn_records",)} for r in s["rows"]], "scenario_results.json")
    tracking.log_dict(run_id, s, "suite.json")
    tracking.end_run(run_id)
    s["mlflow_run_id"] = run_id


def main(argv):
    conc = 3
    if "--concurrency" in argv:
        i = argv.index("--concurrency")
        conc = int(argv[i + 1])
        argv = argv[:i] + argv[i + 2:]

    def done(r):
        mark = "✅" if r["passed"] else "❌"
        print(f"{mark} {r['id']:<30} judge={r['judge_passed']} expect={r['expectations_passed']} {r['seconds']:>6.1f}s "
              f"calls={r['llm_calls']} {r['outcomes']}", flush=True)
        for f in r["criteria_failed"] + r["expectation_failures"] + ([r["error"]] if r["error"] else []):
            print(f"      ✗ {f[:200]}", flush=True)

    s = asyncio.run(run_suite(argv or None, conc, on_done=done))
    print(f"\n{s['passed']}/{s['n']} passed ({s['pass_rate']:.0%}) in {s['seconds']:.0f}s · {s['file']}"
          + (f" · MLflow run {s.get('mlflow_run_id')}" if s.get("mlflow_run_id") else ""))
    return 0 if s["passed"] == s["n"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
