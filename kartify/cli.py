"""Headless use, handy for demos and CI.

    python -m kartify.cli chat C1010 O40327 "Where is my order?" "Can I return it?"   # one session, several turns
    python -m kartify.cli status                                                      # mode, Codex, MLflow, gateway
    python -m kartify.cli retrieval-eval                                              # retriever v0/v1/v2 -> MLflow
"""
from __future__ import annotations

import json
import sys

from kartify import config as C, llm, policy_rag, tracking


def _print_turn(final: dict, trace) -> None:
    print(f"\n🧑 {trace.query}\n🛒 {trace.final_response}")
    print(f"   outcome={trace.outcome}  {trace.duration_s:.1f}s  calls={trace.totals()['llm_calls']}  "
          f"citations={final.get('citations')}  trace={trace.mlflow_trace_id}")
    for s in trace.steps:
        print(f"   {s['node']:<14} {s['status']:<5} {s['duration_s']:>5.1f}s  {(s['error'] or s['summary'])[:150]}")


def main(argv: list[str]) -> int:
    cmd = argv[0] if argv else "status"
    if cmd == "status":
        from kartify import codex_cli
        print(json.dumps({"llm": llm.describe(), "codex": codex_cli.status(), "mlflow": C.MLFLOW_TRACKING_URI or "(off)",
                          "tracking": tracking.enabled(), "store_date": C.STORE_DATE.isoformat()}, indent=2, default=str))
        return 0
    if cmd == "chat":
        from kartify.graph import Session, run_turn
        cust, order, *queries = argv[1:]
        s = Session(cust, order, source="cli")
        for q in queries or ["Where is my order?"]:
            final, trace = run_turn(s, q)
            _print_turn(final, trace)
            if s.ended:
                break
        s.close()
        print("\nMLflow run:", s.mlflow_run_id)
        return 0
    if cmd == "retrieval-eval":
        run_id = tracking.start_run("retrieval-eval", {"k": 4, "n": len(policy_rag.RETRIEVAL_EVAL)},
                                    {"source": "retrieval-eval"}, experiment=C.EXPERIMENT) if tracking.enabled() else None
        for v in ("v0", "v1", "v2"):
            r = policy_rag.evaluate(version=v)
            print(v, f"hit@4={r['hit_rate_at_k']:.3f} mrr={r['mrr']:.3f}")
            if run_id:
                tracking.log_metrics(run_id, {f"{v}_hit_rate_at_4": r["hit_rate_at_k"], f"{v}_mrr": r["mrr"]})
                tracking.log_table(run_id, r["rows"], f"retrieval_{v}.json")
        tracking.end_run(run_id)
        return 0
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
