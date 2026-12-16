"""MLflow GenAI evaluation: a golden dataset, the real agent, and three scorers. Results are in MLflow under Evaluation.

    scripts/run_eval.sh              # all single-question cases
    scripts/run_eval.sh --limit 4    # a quick look

    dataset   kartify-support-golden      built from scenarios/catalog.py: question, customer, order, expected behaviour
    predict   the same run_turn() as the chat, so every row keeps its full trace
    scorers   correct_outcome, correct_decision   code: what the agent DID
              meets_criteria                      an LLM judge on the gateway: what the agent SAID

Use it as the gate before moving a prompt's `production` alias: evaluate, change the prompt, evaluate again, compare the
two runs in MLflow. Needs the local stack. Tickets it opens go to a temporary database, not to your Support desk.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MLFLOW_GENAI_EVAL_MAX_WORKERS", "3")

from kartify import config as C, llm, tracking  # noqa: E402

DATASET, EXPERIMENT = "kartify-support-golden", "kartify-evaluation"
JUDGE = """You grade one reply of a retail customer-support assistant. Today is {today}.
Customer and question: {{{{ inputs }}}}
The assistant's reply and what it did: {{{{ outputs }}}}
What a good reply must satisfy: {{{{ expectations }}}}
Return true only if every item under "criteria" is satisfied. Judge nothing else."""


def cases() -> list[dict]:
    from scenarios.catalog import SCENARIOS
    return [{"inputs": {"question": s.turns[0], "customer_id": s.customer, "order_id": s.order},
             "expectations": {"criteria": s.criteria, "outcomes": s.expect.get("outcome", []),
                              "decisions": [str(d) for d in s.expect.get("decision", [])]},
             "tags": {"scenario": s.id}} for s in SCENARIOS if s.turns and len(s.turns) == 1]


def dataset(experiment_id: str):
    import mlflow.genai as g
    found = [d for d in g.search_datasets(experiment_ids=[experiment_id]) if d.name == DATASET]
    ds = found[0] if found else g.create_dataset(name=DATASET, experiment_id=experiment_id, tags={"app": "kartify"})
    return ds.merge_records(cases())                       # updates rows with the same inputs, adds new ones


def scorers() -> list:
    from mlflow.genai import scorer
    from mlflow.genai.judges import make_judge

    @scorer
    def correct_outcome(outputs, expectations) -> bool:
        return not expectations["outcomes"] or outputs["outcome"] in expectations["outcomes"]

    @scorer
    def correct_decision(outputs, expectations) -> bool:
        return not expectations["decisions"] or str(outputs["decision"]) in expectations["decisions"]

    out = [correct_outcome, correct_decision]
    if llm.mode() == "gateway":                            # the judge uses the gateway too: no key in this process is needed
        out.append(make_judge(name="meets_criteria", instructions=JUDGE.format(today=f"{C.STORE_DATE:%d %B %Y}"),
                              model=f"gateway:/{C.ENDPOINTS['judge']}", feedback_value_type=bool))
    return out


def predict(question: str, customer_id: str, order_id: str) -> dict:
    from kartify.graph import Session, run_turn
    final, trace = run_turn(Session(customer_id, order_id, source="evaluation"), question)
    decision = ((final.get("evidence") or {}).get("decision") or {}).get("outcome")
    return {"reply": trace.final_response, "outcome": trace.outcome, "decision": decision}


def run(limit: int | None = None):
    import mlflow
    if not tracking.enabled() or llm.mode() == "none":
        raise SystemExit("Evaluation needs MLflow and a model: run scripts/run_eval.sh, which starts the local stack.")
    C.OPS_DB = Path(tempfile.mkdtemp(prefix="kartify-eval-")) / "ops.db"
    exp = mlflow.set_experiment(EXPERIMENT).experiment_id
    data = dataset(exp)
    if limit:
        data = data.to_df().head(limit)[["inputs", "expectations"]]
    with mlflow.start_run(run_name=f"golden · {llm.mode()}"):
        mlflow.log_params({"llm_mode": llm.mode(), "model": C.OPENAI_MODEL if C.openai_key() else "codex"})
        result = mlflow.genai.evaluate(data=data, scorers=scorers(), predict_fn=predict)
    return exp, result


def main(argv: list[str]) -> int:
    exp, result = run(int(argv[argv.index("--limit") + 1]) if "--limit" in argv else None)
    print()
    for k, v in sorted(result.metrics.items()):
        print(f"  {k:<28} {v:.2f}" if isinstance(v, float) else f"  {k:<28} {v}")
    print(f"\nMLflow: {tracking.ui_url(f'#/experiments/{exp}/evaluation-runs')}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
