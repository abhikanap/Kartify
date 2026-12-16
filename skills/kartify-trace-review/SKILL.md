---
name: kartify-trace-review
description: Review Kartify support conversations in MLflow traces, find the weak answers and say which step caused them. Use when asked why an answer was wrong, slow or blocked, or to review recent Kartify traces.
---

# Kartify trace review

Traces are in the MLflow experiment `kartify-support`, one trace per customer turn. The AI Gateway's own traces, with the
guardrail spans, are in `kartify-gateway`. MLflow's MCP server (`mlflow mcp run`) can search and read them.

1. Filter by tag: `outcome` (`answered`, `escalated`, `blocked`, `injection`, `error`) or `revisions` above 0.
2. Read the assessments first: `groundedness`, `precision`, `completeness`, `policy_ok`.
3. Walk the spans in order and name the first one that went wrong:
   - `router`: wrong intent
   - `specialists`: missing fact, clause or decision
   - `responder`: the evidence was right but the reply was not
   - `critique`: a bad draft passed, or a good one was rejected
4. Report the trace ID, the failing step, the evidence and one fix. If a prompt is the cause, propose a new version in the
   Prompt Registry and test it with `scripts/run_eval.sh` before moving the `production` alias.
