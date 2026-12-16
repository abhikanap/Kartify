"""🗺️ The 8-stage Agentic AI lifecycle, mapped to what this repository actually contains."""
from __future__ import annotations

import streamlit as st

from kartify import config as C
from ui.common import chip, esc, page_header, sidebar_status

STAGES = [
    (1, "Problem framing", "What are we solving?",
     "Routine order, return and refund questions answered instantly, accurately and safely; humans for the rest.",
     ["Agentic AI chosen over prompt-only and plain RAG: answers need live order data, rules and actions",
      "Success = grounded answers, correct decisions, safe handovers (measured by scenarios)"],
     ["README.md", "policies/worked-examples.md", "scenarios/catalog.py"], ["status-delivered"]),
    (2, "What it can see & do", "What can it access?",
     "Sees: the signed-in customer's order (ownership enforced in SQL), policy clauses, the chat. Does: look up, decide, "
     "raise a request after a yes, open a case. Remembers: history, slots, pending confirmation.",
     ["Tools: fetch_order · order_facts · refund_engine · policy_search · create_return_request · create_ticket",
      "Writable store separate from the read-only order data", "Other customers' orders refused in code"],
     ["kartify/store.py", "kartify/policy_rag.py", "kartify/refund_engine.py", "kartify/graph.py (Session)"], ["other-customer"]),
    (3, "How it thinks & acts", "How does it reason?",
     "Router → plan-and-execute over specialist tools → evidence pack with IDs → responder → critique loop → guard.",
     ["Sub-agents: router, responder, critic, reviser, guard, case writer (LLM) + verifier, engine, retriever (code)",
      "Customer confirmation before any request is created (human-in-the-loop #1)"],
     ["kartify/agents.py", "kartify/graph.py", "kartify/prompts.py"], ["return-sealed-confirm", "lost-parcel", "defective-replacement"]),
    (4, "Evaluation", "Is the answer good enough?",
     "Every draft is verified claim by claim (Chain-of-Verification critic) and by code (amounts, dates, citations); weak "
     "drafts are revised with the critic's issues, at most twice, and the best draft is kept.",
     ["Assessments on every MLflow trace: groundedness, precision, completeness, policy_ok, deterministic checks",
      "Retrieval eval (hit@4, MRR) and scenario judge + code expectations"],
     ["kartify/agents.py (verify, critique)", "kartify/policy_rag.py (evaluate)", "scenarios/runner.py"],
     ["return-window-closed", "kettle-opened-fee", "warranty-claim"]),
    (5, "Safety & guardrails", "Is it safe?",
     "Three layers: input (regex guard + gateway BEFORE judge), output (gateway AFTER judge, or local LLM guard) and "
     "conversation (repetition, anger → human).",
     ["MLflow AI Gateway guardrails: kartify-input-safety (BEFORE), kartify-output-safety (AFTER)",
      "Never asks for bank/OTP details (ES-3), no early-delivery promises (SD-2), refunds > $100 need a human (RR-11)"],
     ["kartify/gateway.py", "kartify/agents.py (input_guard, guard)", "kartify/prompts.py (GUARDRAIL_*)"],
     ["injection-gateway", "failed-payment-charged", "angry-escalation", "high-value-approval"]),
    (6, "Deployment", "How do users reach it?",
     "Streamlit app in Docker with its own MLflow (read-only UI at /mlflow/). Render free web service via render.yaml, with MLflow's AI Gateway and guardrails inside; locally the full stack with "
     "MLflow + AI Gateway + Codex bridge; docker-compose for app + MLflow.",
     ["Same code, three model routes: gateway / codex / openai", "Health check /_stcore/health, non-root container"],
     ["Dockerfile", "render.yaml", "docker-compose.yml", "scripts/dev.sh"], []),
    (7, "Monitoring", "Still working well?",
     "One MLflow trace per turn (spans per node, LLM, tool, retriever), session runs with per-turn metrics, gateway traces "
     "with guardrail spans and cost, budget policy, customer thumbs feedback, rotating logs.",
     ["Observability page: outcomes, latency, groundedness, scenario pass rate over time",
      "Gateway caller header links every app call to its gateway trace"],
     ["kartify/tracking.py", "kartify/llm.py", "ui/observability.py"], ["sim-early-delivery-pressure"]),
    (8, "Continuous improvement", "How do we improve it?",
     "Failures become fixes and permanent tests: e.g. the scenario suite caught the input guardrail judging our own "
     "router instructions (false positive) → customer text moved to its own message, judge v2, router prompt v2.",
     ["The agent loads the `production` prompt from the Prompt Registry; golden-dataset evaluation before moving it (scripts/run_eval.sh); retriever v0 → v1 → v2 (MRR 0.67 → 0.76 → 0.93)",
      "Scenario suites logged per run so a change is accepted only if the pass rate holds"],
     ["kartify/prompts.py (register_all)", "kartify/policy_rag.py (versions)", "runs/scenarios/*.json"], ["sim-policy-curious"]),
]


def stages():
    arch = C.ROOT / "docs" / "architecture" / "svg" / "01-kartify-system.svg"
    if arch.exists():
        st.image(str(arch), width="stretch")
    for n, name, question, what, bullets, files, scen in STAGES:
        st.markdown(
            f'<div class="k-card k-stage"><h4>Stage {n} · {esc(name)} <span class="k-muted">- {esc(question)}</span></h4>'
            f'<div>{esc(what)}</div><ul>' + "".join(f"<li>{esc(b)}</li>" for b in bullets) + "</ul>"
            + "".join(chip(f, "blue") for f in files) + "".join(chip("🧪 " + s, "green") for s in scen) + "</div>",
            unsafe_allow_html=True)


def page():
    from ui import docs                                       # the HTML docs, embedded
    page_header("Agentic AI Lifecycle", "The 8 stages from the course, mapped to this code - with the full workflow docs inside")
    sidebar_status()
    t1, t2, t3, t4 = st.tabs(["🗺️ The 8 stages", "🔀 LangGraph workflow", "🏗️ Architecture", "🎞️ Presentation"])
    with t1:
        stages()
    with t2:
        docs.embed("workflow")
    with t3:
        docs.embed("architecture")
    with t4:
        docs.embed("deck")
    st.caption("All documents are also on the 📖 Docs page (with the diagrams, README and policy licence).")
