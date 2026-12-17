"""Load published scenario results into MLflow, so their "Agent session in MLflow" links work on any deployment.

Why: a published suite (scenarios/published/*.json) was run on a developer's machine and stores THAT MLflow server's
run ids. A deployment (Render, a fresh clone) has its own, empty MLflow, so /runs/<that id> is "Page Not Found".

What it does, per published scenario (idempotent: rows already loaded are skipped):
    a run in the agent's experiment, named like the original session run, with the original run id as a tag
    (kartify.published_run_id) plus its params, outcomes, per-turn metrics and transcript, and
    a trace per turn rebuilt from the turn record (node spans with their real timings, LLM calls with prompts,
    responses and token usage), linked to that run.

The simulator page resolves links through `run_ids()` (original id -> id in this MLflow) and starts `seed_suite()` in
the background the first time a suite is opened.
"""
from __future__ import annotations

import threading
from datetime import datetime

from kartify import tracking
from kartify.logging_setup import get_logger

log = get_logger("kartify.seed")
TAG = "kartify.published_run_id"
_RUNNING: dict = {}            # suite_id -> {"done": n, "total": m, "error": str}
_LOCK = threading.Lock()


def _ns(iso: str, offset_s: float = 0.0) -> int:
    t = datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp()
    return int((t + offset_s) * 1e9)


def run_ids(suite: dict) -> dict:
    """{original session run id: run id in this MLflow} for the rows already loaded."""
    if not tracking.enabled():
        return {}
    from mlflow import MlflowClient
    exp = tracking.experiment_id()
    if not exp:
        return {}
    runs = MlflowClient().search_runs([exp], filter_string=f"tags.`kartify.published_suite` = '{suite['suite_id']}'",
                                      max_results=500)
    out = {r.data.tags.get(TAG): r.info.run_id for r in runs if r.data.tags.get(TAG)}
    for row in suite["rows"]:                          # suites run on this machine: the original runs are here
        orig = row.get("session_run_id")
        if orig and orig not in out and _exists(orig):
            out[orig] = orig
    return out


def status(suite_id: str) -> dict | None:
    return _RUNNING.get(suite_id)


def seed_in_background(suite: dict) -> bool:
    with _LOCK:
        if suite["suite_id"] in _RUNNING and not _RUNNING[suite["suite_id"]].get("error"):
            return False
        _RUNNING[suite["suite_id"]] = {"done": 0, "total": len(suite["rows"]), "error": ""}
    threading.Thread(target=seed_suite, args=(suite,), daemon=True).start()
    return True


def seed_suite(suite: dict) -> dict:
    """Create the missing runs and traces for one suite. Returns the original -> new run id map."""
    st = _RUNNING.setdefault(suite["suite_id"], {"done": 0, "total": len(suite["rows"]), "error": ""})
    try:
        have = run_ids(suite)
        for row in suite["rows"]:
            orig = row.get("session_run_id")
            if orig and orig not in have:
                have[orig] = orig if _exists(orig) else _seed_row(suite, row)
            st["done"] += 1
        tracking.flush()
        return have
    except Exception as exc:                          # MLflow went away, a malformed row: never break the page
        log.warning("seeding %s failed: %s", suite["suite_id"], exc)
        st["error"] = str(exc)[:300]
        return {}


def _exists(run_id: str) -> bool:
    """True when the original run is in this MLflow (the machine that ran the suite): link to it, load nothing."""
    from mlflow import MlflowClient
    try:
        return MlflowClient().get_run(run_id).info.lifecycle_stage == "active"
    except Exception:
        return False


def _seed_row(suite: dict, row: dict) -> str:
    from mlflow import MlflowClient
    client = MlflowClient()
    turns = row.get("turn_records") or []
    first = turns[0] if turns else {}
    name = f"scenario-{first.get('session_id', row['id'])}-{row['customer']}-{row['order']}"
    run = client.create_run(tracking.experiment_id(), run_name=name, start_time=int(_ns(suite["started_at"]) / 1e6), tags={
        "source": "scenario", "scenario": row["id"], "customer_id": row["customer"], "order_id": row["order"],
        "session_id": first.get("session_id", ""), "outcomes": ",".join(row.get("outcomes") or []), TAG: row["session_run_id"],
        "kartify.published_suite": suite["suite_id"], "kartify.published": "true",
        "mlflow.note.content": f"Published scenario '{row['title']}' from suite {suite['suite_id']} ({suite.get('llm_mode')} "
                               f"mode), loaded from scenarios/published/. Original run id: {row['session_run_id']}."})
    rid = run.info.run_id
    for k, v in {"llm_mode": suite.get("llm_mode", ""), "simulator_via": suite.get("simulator_via", ""),
                 "scenario_mode": row.get("mode", ""), "category": row.get("category", ""), "judge_passed": row.get("judge_passed"),
                 "expectations_passed": row.get("expectations_passed"), "pattern": "critique_loop"}.items():
        client.log_param(rid, k, str(v))
    for i, t in enumerate(turns, 1):
        tot = t.get("totals") or {}
        for k, v in {"latency_s": t.get("duration_s"), "llm_calls": tot.get("llm_calls"), "input_tokens": tot.get("input_tokens"),
                     "output_tokens": tot.get("output_tokens"), "answered": 1.0 if t.get("outcome") == "answered" else 0.0}.items():
            if v is not None:
                client.log_metric(rid, k, float(v), step=i)
        _seed_trace(rid, t, row)
    client.log_metric(rid, "scenario_passed", 1.0 if row["passed"] else 0.0)
    client.log_dict(rid, {"transcript": row.get("transcript"), "criteria_passed": row.get("criteria_passed"),
                          "criteria_failed": row.get("criteria_failed"), "expectation_failures": row.get("expectation_failures"),
                          "judge_reasoning": row.get("judge_reasoning")}, "session_transcript.json")
    client.set_terminated(rid, "FINISHED", end_time=int(_ns(suite["started_at"], row.get("seconds", 0)) / 1e6))
    return rid


def _seed_trace(run_id: str, t: dict, row: dict):
    """One turn as a trace: kartify_turn > node spans > LLM call spans, with the recorded timings."""
    import mlflow
    t0 = _ns(t["started_at"])
    end = t0 + int(float(t.get("duration_s") or 0) * 1e9)
    root = mlflow.start_span_no_context("kartify_turn", "AGENT", inputs={"query": t["query"], "customer_id": t["customer_id"],
                                                                         "order_id": t["order_id"]},
                                        metadata={"mlflow.sourceRun": run_id, "mlflow.trace.session": t["session_id"],
                                                  "mlflow.trace.user": t["customer_id"]},
                                        tags={"outcome": t.get("outcome", ""), "source": "scenario", "scenario": row["id"],
                                              "pattern": t.get("pattern", "critique_loop"), "kartify.published": "true",
                                              "kartify.original_trace_id": t.get("mlflow_trace_id") or ""},
                                        experiment_id=tracking.experiment_id(), start_time_ns=t0)
    calls = {c["call_id"]: c for c in t.get("calls", [])}
    from kartify.graph import SPAN_TYPE
    for s in t.get("steps", []):
        s0 = t0 + int(float(s.get("start_s") or 0) * 1e9)
        s1 = s0 + int(float(s.get("duration_s") or 0) * 1e9)
        sp = mlflow.start_span_no_context(f"node.{s['node']}", SPAN_TYPE.get(s.get("kind"), "CHAIN"), parent_span=root,
                                          start_time_ns=s0)
        cursor = s0
        for cid in s.get("call_ids", []):
            c = calls.get(cid)
            if not c:
                continue
            c1 = min(s1, cursor + int(float(c.get("duration_s") or 0) * 1e9))
            cs = mlflow.start_span_no_context(f"llm.{c.get('role')}.{c.get('purpose')}", "LLM", parent_span=sp,
                                              inputs={"prompt": c.get("prompt", "")},
                                              attributes={"kartify.role": c.get("role", ""), "kartify.mode": c.get("mode", ""),
                                                          "mlflow.llm.model": c.get("model") or ""}, start_time_ns=cursor)
            cs.end(outputs=c.get("parsed") if c.get("parsed") is not None else c.get("response_text", ""),
                   attributes={"mlflow.chat.tokenUsage": tracking.chat_usage(c.get("usage") or {})},
                   status="OK" if c.get("ok", True) else "ERROR", end_time_ns=max(c1, cursor + 1))
            cursor = c1
        sp.end(outputs={"status": s.get("status"), "summary": s.get("summary", "")},
               status="ERROR" if s.get("status") == "error" else "OK", end_time_ns=max(s1, s0 + 1))
    root.end(outputs={"response": t.get("final_response", ""), "outcome": t.get("outcome", "")}, end_time_ns=max(end, t0 + 1))


def available_link(suite: dict, row: dict, mapping: dict) -> str | None:
    """The MLflow URL of this row's agent session in THIS MLflow, or None."""
    rid = mapping.get(row.get("session_run_id") or "")
    if not rid:
        return None
    return tracking.ui_url(f"#/experiments/{tracking.experiment_id()}/runs/{rid}")

