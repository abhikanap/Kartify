"""Build docs/langgraph_workflow.html - the LangGraph workflow end to end, generated FROM THE CODE.

    .venv/bin/python docs/build_workflow_doc.py

What makes it trustworthy:
  * the graph picture is checked against `graph().get_graph()`: every compiled edge must be drawn, and nothing else;
  * the state table is checked against `TurnState.__annotations__`;
  * schemas, prompt text and code excerpts are read from the modules (inspect.getsource), not copied;
  * the replays are real turn records from the scenario runs in runs/scenarios/*.json;
  * package versions come from the installed metadata.
One self-contained HTML file (living-ui layer inlined from the interactive-web-motion skill), works offline.
"""
from __future__ import annotations

import html
import inspect
import json
import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["MLFLOW_TRACKING_URI"] = ""
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from kartify import agents, codex_cli, config as C, graph as G, llm, prompts as P, refund_engine  # noqa: E402

OUT = ROOT / "docs" / "langgraph_workflow.html"
KIT = ROOT / "tools"                       # living-ui.css/js (vendored)
E = html.escape

# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
# 1. Nodes - layout + documentation
# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
NODES = {
    "__start__": dict(x=40, y=95, kind="term", title="START", fn="", purpose="Entry point. run_turn() streams one TurnState into the graph."),
    "input_guard": dict(x=190, y=95, kind="code", title="input_guard", fn="agents.input_guard",
        purpose="Cheap deterministic screening before any model call: empty/over-long input, prompt-injection regex, "
                "mentions of another order (privacy, ES-4), a plain 'thanks/bye', and a yes/no answer to a pending question.",
        reads=["query", "order_id", "cust_id", "pending"], writes=["gate", "outcome", "intent"],
        endpoint="-", schema=None, span="GUARDRAIL",
        failure="Cannot fail: pure Python. Sets outcome=invalid|injection|other_order|exit, or intent=confirm|decline."),
    "router": dict(x=420, y=95, kind="llm", title="router", fn="agents.route",
        purpose="Classifies the customer's message into one of 15 intents and extracts slots (reason, item_opened, wants) "
                "and sentiment. The customer's words travel as the ONLY user message so the gateway's input guardrail "
                "judges the customer, not our instructions. Slots missing in this message are filled from session memory.",
        reads=["query", "history", "pending", "slots", "order_id"], writes=["routing", "intent", "outcome", "escalate_reason"],
        endpoint="kartify-router (BEFORE guardrail kartify-input-safety)", schema="ROUTER_SCHEMA", prompt="ROUTER", span="AGENT",
        failure="GuardrailBlocked → outcome=injection (safe refusal). Other LLMError → outcome=error. Angry or "
                "'a real person' → escalate_reason set."),
    "specialists": dict(x=650, y=95, kind="tool", title="specialists", fn="agents.gather_evidence",
        purpose="Plan-and-execute over deterministic tools: fetch the order (ownership enforced in SQL), compute numbered "
                "facts with all date maths, run the policy engine for the intent, retrieve policy clauses (the engine's "
                "clauses are always included), and open an automatic case for lost parcels / payment disputes.",
        reads=["intent", "routing", "order_id", "cust_id", "query", "session_id"], writes=["evidence", "rule", "new_pending", "case", "outcome"],
        endpoint="-", schema=None, span="TOOL (+ child spans tool.fetch_order, tool.order_facts, tool.refund_engine, retriever.policy_search, tool.create_ticket)",
        failure="Order not found for this customer → outcome=error. Never calls a model."),
    "responder": dict(x=880, y=95, kind="llm", title="responder", fn="agents.respond",
        purpose="Writes the customer reply from the evidence pack only (facts F*, decision D1, clauses, case K1), cites the "
                "IDs it used, follows the action rule (ask to confirm / offer / report the case) and acknowledges the "
                "customer's mood.",
        reads=["evidence", "rule", "history", "query", "routing"], writes=["draft", "drafts", "revisions", "outcome", "escalate_reason"],
        endpoint="kartify-responder (AFTER guardrail kartify-output-safety, budget $20/day)", schema="RESPONDER_SCHEMA",
        prompt="RESPONDER", span="AGENT",
        failure="GuardrailBlocked → outcome=blocked → escalate (never shown). LLMError → outcome=error."),
    "compose": dict(x=880, y=-45, kind="llm", title="compose (pattern)", fn="patterns.run",
        purpose="Every workflow pattern except the critique loop (single pass, self-consistency, researcher→writer→critic, "
                "expert ensemble, debate, graph of thoughts, Reflexion, Voyager skill library, skill builder). The session's "
                "pattern comes from the Admin page's default or its A/B arm. It composes the reply from the SAME evidence "
                "pack and is graded by the SAME critic + code verifier, then joins the same guard. Each pattern has its own "
                "page with replays on every golden question: docs/patterns/<pattern>.html.",
        reads=["pattern", "evidence", "rule", "history", "query", "routing", "intent"],
        writes=["draft", "drafts", "crit", "revisions", "pattern_steps", "pattern_meta", "outcome", "escalate_reason", "error"],
        endpoint="kartify-responder / kartify-critic (the pattern's roles)", schema="RESPONDER_SCHEMA + pattern schemas",
        prompt="WRITER", span="AGENT (+ child span pattern.<id>)",
        failure="GuardrailBlocked → escalate. A pattern error (no draft) → outcome=error."),
    "critique": dict(x=1110, y=95, kind="llm", title="critique", fn="agents.verify + agents.critique",
        purpose="Two checks on the current draft. (1) verify(): code - every $ amount and date must appear in the evidence, "
                "citations must exist, no field names, no bank/OTP asks, no early-delivery promises. (2) critic: "
                "Chain-of-Verification - claims with evidence IDs, groundedness, precision, completeness, policy_ok, issues.",
        reads=["draft", "evidence", "query", "revisions", "drafts"], writes=["crit", "drafts"],
        endpoint="kartify-critic", schema="CRITIC_SCHEMA", prompt="CRITIC", span="EVALUATOR",
        failure="Critic unavailable → scored 0 with 'critic unavailable' (never a silent pass)."),
    "revise": dict(x=1110, y=335, kind="llm", title="revise", fn="agents.revise",
        purpose="Critique Loop: rewrites the draft fixing ONLY the verifier's and critic's issues, and reports its changes. "
                "Uses the same evidence - no new tool calls - so a retry is one model call, not a whole new agent run.",
        reads=["draft", "crit", "evidence", "rule", "query"], writes=["draft", "revisions", "outcome", "escalate_reason"],
        endpoint="kartify-responder (AFTER guardrail)", schema="REVISER_SCHEMA", prompt="REVISER", span="AGENT",
        failure="GuardrailBlocked → escalate. LLMError → outcome=error."),
    "guard": dict(x=880, y=335, kind="llm", title="guard", fn="agents.guard (+ best-of selection, repetition check)",
        purpose="If the loop ran out of budget, keeps the best-scoring draft only if it is grounded (≥ 0.9, no code issues, "
                "policy ok) - otherwise low_quality. Flags a reply that repeats an earlier answer. Runs the local LLM "
                "safety guard ONLY when the gateway's guardrails are not in use (codex / openai modes).",
        reads=["crit", "drafts", "draft", "history", "query"], writes=["draft", "outcome", "escalate_reason"],
        endpoint="kartify-critic (local guard, non-gateway modes only)", schema="GUARD_SCHEMA", prompt="GUARD", span="GUARDRAIL",
        failure="Guard unavailable → treated as BLOCK (fail closed)."),
    "action": dict(x=420, y=335, kind="tool", title="action", fn="agents.execute_action",
        purpose="Human-in-the-loop #1: runs only when the customer answered yes to a pending confirmation. Creates the "
                "return / replacement / warranty request in the ops store; refunds above $100 are created as pending_review "
                "for a specialist (human-in-the-loop #2). The confirmation text is a template - no model call.",
        reads=["pending", "intent", "cust_id", "order_id", "session_id"], writes=["outcome", "created", "final_response"],
        endpoint="-", schema=None, span="TOOL (+ tool.create_return | create_replacement | create_warranty_claim)",
        failure="'No' or nothing pending → outcome=decline with a canned reply."),
    "escalate": dict(x=190, y=335, kind="llm", title="escalate", fn="agents.write_case",
        purpose="Hands the conversation to a human: the case-writer model writes a 2-3 sentence summary, category, priority and "
                "next step, a ticket is created, and the customer gets the case reference (ES-1, ES-2).",
        reads=["escalate_reason", "outcome", "history", "query", "order_id"], writes=["outcome", "case", "final_response"],
        endpoint="kartify-critic", schema="CASE_SCHEMA", prompt="CASE_WRITER", span="AGENT",
        failure="Case writer unavailable → a template summary; the ticket is still created."),
    "finalize": dict(x=650, y=335, kind="code", title="finalize", fn="graph.n_finalize",
        purpose="Chooses the final text (draft, template or canned reply), its citations, whether a confirmation is now "
                "pending, and whether the chat ends (exit, escalated, blocked, low_quality).",
        reads=["outcome", "draft", "final_response", "new_pending", "gate", "order_id"], writes=["outcome", "final_response", "citations", "new_pending", "ended"],
        endpoint="-", schema=None, span="CHAIN", failure="-"),
    "__end__": dict(x=650, y=470, kind="term", title="END", fn="", purpose="run_turn() reads the final state, updates session memory and logs to MLflow."),
}

# Edge labels = the router functions' conditions. (src, dst) must match the compiled graph exactly.
EDGES = {
    ("__start__", "input_guard"): ("", "always"),
    ("input_guard", "router"): ("r_after_gate", "nothing caught and no yes/no shortcut"),
    ("input_guard", "action"): ("r_after_gate", "yes / no to a pending confirmation (0 model calls)"),
    ("input_guard", "finalize"): ("r_after_gate", "outcome set: invalid · injection · other_order · exit"),
    ("router", "specialists"): ("r_after_router", "an order or policy intent"),
    ("router", "action"): ("r_after_router", "intent confirm / decline"),
    ("router", "escalate"): ("r_after_router", "escalate_human, or sentiment angry"),
    ("router", "finalize"): ("r_after_router", "exit · out_of_scope · guardrail block · error"),
    ("specialists", "responder"): ("r_after_specialists", "evidence ready, pattern = critique_loop (default)"),
    ("specialists", "compose"): ("r_after_specialists", "evidence ready, any other workflow pattern"),
    ("compose", "guard"): ("r_after_compose", "a graded draft (PASS or best-of)"),
    ("compose", "escalate"): ("r_after_compose", "AFTER guardrail blocked a draft"),
    ("compose", "finalize"): ("r_after_compose", "pattern error"),
    ("specialists", "finalize"): ("r_after_specialists", "order not found (error)"),
    ("responder", "critique"): ("r_after_responder", "a draft exists"),
    ("responder", "escalate"): ("r_after_responder", "AFTER guardrail blocked the draft"),
    ("responder", "finalize"): ("r_after_responder", "model error"),
    ("critique", "guard"): ("r_after_critique", "PASS, or revision budget spent (best-of)"),
    ("critique", "revise"): ("r_after_critique", "FAIL and revisions < MAX_REVISIONS (2)"),
    ("revise", "critique"): ("r_after_revise", "check the revised draft again"),
    ("revise", "escalate"): ("r_after_revise", "AFTER guardrail blocked the revision"),
    ("revise", "finalize"): ("r_after_revise", "model error"),
    ("guard", "finalize"): ("r_after_guard", "safe"),
    ("guard", "escalate"): ("r_after_guard", "blocked, or low quality after the budget"),
    ("action", "finalize"): ("", "always"),
    ("escalate", "finalize"): ("", "always"),
    ("finalize", "__end__"): ("", "always"),
}
# SVG path per edge (hand-routed so no edge crosses a node). Boxes are 170x56 centred on (x, y).
PATHS = {
    ("__start__", "input_guard"): "M58 95H105",
    ("input_guard", "router"): "M275 95H335",
    ("input_guard", "action"): "M240 123V175Q240 190 255 190H405Q420 190 420 205V307",
    ("input_guard", "finalize"): "M150 123V235Q150 250 165 250H600Q615 250 615 265V307",
    ("router", "specialists"): "M505 95H565",
    ("router", "action"): "M440 123V307",
    ("router", "escalate"): "M400 123V160Q400 172 388 172H215Q200 172 200 187V307",
    ("router", "finalize"): "M470 123V212Q470 224 482 224H640Q652 224 652 236V307",
    ("specialists", "responder"): "M735 95H795",
    ("specialists", "compose"): "M650 67V-33Q650 -45 662 -45H795",
    ("compose", "guard"): "M965 -45H983Q995 -45 995 -33V323Q995 335 983 335H965",
    ("compose", "escalate"): "M840 -73V-85Q840 -97 828 -97H22Q10 -97 10 -85V323Q10 335 22 335H105",
    ("compose", "finalize"): "M965 -30H1001Q1013 -30 1013 -18V278Q1013 290 1001 290H737Q725 290 725 302V307",
    ("specialists", "finalize"): "M680 123V307",
    ("responder", "critique"): "M965 95H1025",
    ("responder", "escalate"): "M850 123V200Q850 212 838 212H260Q248 212 248 224V307",
    ("responder", "finalize"): "M910 123V262Q910 274 898 274H712Q700 274 700 286V307",
    ("critique", "guard"): "M1080 123V245Q1080 257 1068 257H952Q940 257 940 269V307",
    ("critique", "revise"): "M1140 123V307",
    ("revise", "critique"): "M1175 307V123",
    ("revise", "escalate"): "M1110 363V420Q1110 432 1098 432H202Q190 432 190 420V363",
    ("revise", "finalize"): "M1060 363V398Q1060 410 1048 410H692Q680 410 680 398V363",
    ("guard", "finalize"): "M795 335H735",
    ("guard", "escalate"): "M860 363V384Q860 396 848 396H232Q220 396 220 384V363",
    ("action", "finalize"): "M505 335H565",
    ("escalate", "finalize"): "M160 363V446Q160 458 172 458H603Q615 458 615 446V363",
    ("finalize", "__end__"): "M650 363V452",
}


def check_graph():
    g = G.graph().get_graph()
    compiled = {(e.source, e.target): bool(e.conditional) for e in g.edges}
    assert set(compiled) == set(EDGES) == set(PATHS), (set(compiled) ^ set(EDGES), set(compiled) ^ set(PATHS))
    assert set(g.nodes) == set(NODES), set(g.nodes) ^ set(NODES)
    return compiled


# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
# 2. State
# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
STATE_DOC = {
    "query": "the customer's message for this turn", "cust_id": "signed-in customer", "order_id": "the order this chat is about",
    "session_id": "chat session (MLflow session + ops records)", "history": "last turns {user, assistant} (memory)",
    "slots": "reason / item_opened / wants remembered from earlier turns", "pending": "action waiting for the customer's yes (from the previous turn)",
    "gate": "input_guard's verdict", "intent": "one of 15 intents (or confirm/decline shortcut)",
    "routing": "full router output: intent, reason, item_opened, wants, sentiment, confidence, rationale",
    "evidence": "facts F*, decision D1, clauses, requests Q*, case K1", "rule": "the action instruction given to responder/reviser",
    "new_pending": "action to keep pending after this turn", "case": "ticket opened this turn", "draft": "current reply {reply, citations, asks_confirmation}",
    "drafts": "every draft with its critique and scores (Critique Loop history)", "revisions": "revision rounds used",
    "crit": "latest critique + code issues + passed", "outcome": "answered · action_done · escalated · injection · ...",
    "escalate_reason": "why a human takes over", "final_response": "text shown to the customer", "citations": "IDs the reply rests on",
    "created": "request created by the action node", "ended": "the chat closes after this turn", "error": "error text, if any",
    "pattern": "workflow pattern for this session (Admin default or A/B arm)", "pattern_steps": "what the pattern did, step by step",
    "pattern_meta": "the pattern's latency and token totals",
}


def state_rows():
    ann = G.TurnState.__annotations__
    assert set(ann) == set(STATE_DOC), set(ann) ^ set(STATE_DOC)
    writers = {k: [n for n, d in NODES.items() if k in d.get("writes", [])] for k in ann}
    readers = {k: [n for n, d in NODES.items() if k in d.get("reads", [])] for k in ann}
    seeded = {"query", "cust_id", "order_id", "session_id", "history", "slots", "pending", "revisions", "drafts", "outcome"}
    def typ(t):
        return getattr(t, "__forward_arg__", None) or str(t).replace("typing.", "")
    return [{"key": k, "type": typ(ann[k]), "doc": STATE_DOC[k],
             "written": (["run_turn (seed)"] if k in seeded else []) + writers[k], "read": readers[k]} for k in ann]


# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
# 3. Real replays from the scenario runs
# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
def replays() -> list[dict]:
    want = [
        ("answered first time", lambda r, t: t["outcome"] == "answered" and r["id"] == "status-delivered"),
        ("Critique Loop: revised, then passed", lambda r, t: t["outcome"] == "answered" and any(s["kind"] == "revise" for s in t["steps"])),
        ("refund engine + ask to confirm", lambda r, t: r["id"] == "high-value-approval" and t["outcome"] == "answered"),
        ("customer says yes → action (0 model calls)", lambda r, t: t["outcome"] == "action_done"),
        ("lost parcel → case opened automatically", lambda r, t: r["id"] == "lost-parcel" and t["outcome"] == "answered"),
        ("angry customer → escalate", lambda r, t: t["outcome"] == "escalated"),
        ("AI Gateway guardrail blocks an injection", lambda r, t: t["outcome"] == "injection"),
        ("privacy: another order (0 model calls)", lambda r, t: t["outcome"] == "other_order"),
        ("budget spent → hand-over (first run)", lambda r, t: t["outcome"] == "low_quality"),
    ]
    from scenarios.results import suite_files            # local runs + scenarios/published (fresh clones)
    files = sorted(suite_files(), key=lambda p: p.name, reverse=True)
    suites = [json.loads(f.read_text()) for f in files]
    out = []
    for label, pred in want:
        found = None
        for s in suites:
            for r in s["rows"]:
                for t in r.get("turn_records", []):
                    if pred(r, t):
                        found = (s, r, t)
                        break
                if found:
                    break
            if found:
                break
        if not found:
            continue
        s, r, t = found
        calls = {c["call_id"]: c for c in t["calls"]}
        steps = []
        for st in t["steps"]:
            cs = [calls[i] for i in st["call_ids"] if i in calls]
            steps.append({"node": st["kind"], "label": st["node"], "status": st["status"], "start": st.get("start_s", 0),
                          "dur": st["duration_s"], "summary": (st["error"] or st["summary"])[:260],
                          "calls": [{"endpoint": c.get("endpoint") or c["mode"], "purpose": c["purpose"], "secs": c["duration_s"],
                                     "tin": c["usage"].get("input_tokens", 0), "tout": c["usage"].get("output_tokens", 0),
                                     "ok": c["ok"], "guardrail": c.get("guardrail", ""),
                                     "prompt": c["prompt"][-2600:], "response": (c["response_text"] or c.get("error", ""))[:1600]} for c in cs]})
        out.append({"label": label, "scenario": r["title"], "suite": s["suite_id"], "customer": r["customer"], "order": r["order"],
                    "query": t["query"], "reply": t["final_response"], "outcome": t["outcome"], "secs": t["duration_s"],
                    "llm_calls": t["totals"]["llm_calls"], "tokens": t["totals"]["input_tokens"] + t["totals"]["output_tokens"],
                    "trace": t.get("mlflow_trace_id"), "steps": steps})
    return out


# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
# 4. Packages and tools
# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
def v(pkg):
    try:
        return version(pkg)
    except Exception:
        return "not installed"


def packages() -> list[dict]:
    codex_v = codex_cli.status().get("version", "") if codex_cli.available() else "not installed"
    return [
        dict(name="LangGraph", ver=v("langgraph"), group="Agent runtime", sig="graph",
             what="A library for building stateful agent workflows as graphs: nodes are Python functions that read a shared "
                  "state and return updates; edges (plain or conditional) decide what runs next; the compiled graph runs "
                  "them step by step (the Pregel / bulk-synchronous model) with a recursion limit.",
             why="Explicit control flow - every branch of the agent is visible, testable and bounded - instead of a free "
                 "ReAct loop. Conditional edges make the Critique Loop and the escalation paths first-class.",
             apis=["StateGraph(TurnState)", "add_node(name, fn)", "set_entry_point", "add_conditional_edges(src, router, [targets])",
                   "add_edge", "compile()", "graph.stream(state, config, stream_mode='updates')", "get_graph() (used to verify this page)"],
             where=["kartify/graph.py: build_graph, run_turn", "docs/build_workflow_doc.py"],
             gotcha="Node names must not equal state keys (LangGraph raises 'already being used as a state key'): the state "
                    "fields are routing / crit / case, the nodes router / critique / escalate."),
        dict(name="langchain-core", ver=v("langchain-core"), group="Agent runtime", sig="state",
             what="The base abstractions LangGraph builds on (Runnable, RunnableConfig, callbacks, thread-pool helpers).",
             why="We use only RunnableConfig: config['configurable'] carries the TurnTrace and the LLM client into every node, "
                 "so nodes stay pure functions with no globals (important under Streamlit's reruns).",
             apis=["RunnableConfig", "config['configurable']['trace'|'llm']"], where=["kartify/graph.py (_ctx)"],
             gotcha="No LangChain model classes are used: model calls go through our own LLM class so one code path serves "
                    "the gateway, the Codex CLI and OpenAI with strict JSON schemas."),
        dict(name="MLflow 3 · Tracking & Tracing", ver=v("mlflow") if v("mlflow") != "not installed" else v("mlflow-skinny"), group="LLMOps", sig="trace",
             what="Experiment tracking (runs, params, metrics, artifacts) plus GenAI tracing: a trace is a tree of spans "
                  "(AGENT, LLM, TOOL, RETRIEVER, EVALUATOR, GUARDRAIL...) with inputs, outputs, token usage and timing; "
                  "assessments (feedback) attach judgments to a trace.",
             why="One trace per customer turn answers 'what happened and why'; one run per session/suite answers 'is it "
                 "getting better'. Assessments make quality searchable next to latency and cost.",
             apis=["mlflow.start_span(name, span_type, run_id=)", "span.set_inputs/set_outputs/set_attributes",
                   "mlflow.update_current_trace(tags, session_id, user)", "mlflow.log_feedback(trace_id, name, value, source)",
                   "MlflowClient().create_run / log_metric(step=turn) / log_table / log_dict",
                   "mlflow.tracing.get_tracing_context_headers_for_http_request()"],
             where=["kartify/tracking.py", "kartify/graph.py (TurnTrace.step, run_turn, _log_turn)", "kartify/llm.py"],
             gotcha="Runs are created with MlflowClient (not mlflow.start_run) so no thread-local active run leaks across "
                    "Streamlit threads. Everything is a no-op while no server answers; in Docker and on Render the app runs its own (embedded_mlflow.py, UI at /mlflow/)."),
        dict(name="MLflow AI Gateway", ver=v("mlflow"), group="LLMOps", sig="gateway",
             what="Built into the MLflow 3 server: secrets (encrypted provider keys) → model definitions → named endpoints "
                  "(OpenAI-compatible /gateway/mlflow/v1/chat/completions), usage tracking (a trace per request with cost), "
                  "budget policies (REJECT → HTTP 429) and guardrails.",
             why="The app only knows endpoint NAMES per role. Which model answers, which key is used, what is blocked and how "
                 "much may be spent is gateway configuration - changeable without redeploying the app.",
             apis=["REST /api/3.0/mlflow/gateway/secrets|model-definitions|endpoints|budgets/create",
                   "POST {server}/gateway/mlflow/v1/chat/completions {model: 'kartify-router', response_format: json_schema}",
                   "header X-MLflow-Gateway-Caller (links the gateway trace back to ours)"],
             where=["kartify/gateway.py (setup, Gateway)", "kartify/llm.py (_dispatch)", "ui/observability.py (drill)"],
             gotcha="Local providers on 127.0.0.1 over http need MLFLOW_GATEWAY_API_BASE_ALLOW_PRIVATE_IPS and "
                    "..._ALLOWED_SCHEMES (set by services.py for the lab server only)."),
        dict(name="MLflow guardrails + judges", ver=v("mlflow"), group="LLMOps", sig="shield",
             what="mlflow.genai.judges.make_judge builds an LLM judge from instructions with {{ inputs }} / {{ outputs }}; "
                  "registered as a scorer, it can be attached to a gateway endpoint as a guardrail that the server runs "
                  "BEFORE (on the request) or AFTER (on the response), action VALIDATION (block) or SANITIZATION.",
             why="Safety checks run in the gateway for every caller, are versioned, and show up as GUARDRAIL spans in the "
                 "gateway trace - the app cannot forget to call them.",
             apis=["make_judge(name, instructions, model='gateway:/kartify-judge', feedback_value_type=bool)", "judge.register(experiment_id)",
                   "REST gateway/guardrails/create {stage: BEFORE|AFTER, action: VALIDATION}", "gateway/guardrails/add-to-endpoint",
                   "DELETE gateway/guardrails/remove-from-endpoint | delete"],
             where=["kartify/gateway.py (_register_judge, guardrail, attach)", "kartify/prompts.py (GUARDRAIL_INPUT/OUTPUT)"],
             gotcha="A guardrail judges the WHOLE request. The first version blocked 'where is my order?' because our router "
                    "instructions were in the user message; now customer text is the only user message."),
        dict(name="MLflow Prompt Registry", ver=v("mlflow"), group="LLMOps", sig="registry",
             what="Versioned prompt templates with commit messages, tags and aliases (e.g. @production).",
             why="Each fix to a prompt becomes a new version (router v2, responder v2, critic v3), and session runs log the "
                 "prompt_version they used - so a regression can be traced to a prompt change.",
             apis=["mlflow.genai.register_prompt(name, template, commit_message, tags)", "mlflow.genai.load_prompt('prompts:/name@production')",
                   "MlflowClient().set_prompt_alias"],
             where=["kartify/prompts.py (get, register_all)"], gotcha="The agent loads @production on each turn and uses the code's text if the variables differ. MLflow templates use {{var}}; ours use {var}, converted on registration."),
        dict(name="MCP server + MLflow MCP Registry", ver="MCP 2025-06-18 · mlflow " + v("mlflow"), group="LLMOps", sig="bridge",
             what="MCP (Model Context Protocol) is a standard way for an agent to find and call tools. The app serves three "
                  "read-only tools at /mcp: get_order_facts, check_eligibility and search_policy. MLflow's MCP Registry lists the "
                  "server, its version, tools and address; it does not run them.",
             why="Claude Code, Codex or any MCP client gets the same facts and decisions as the Kartify agent, from the same functions.",
             apis=["claude mcp add --transport http kartify http://localhost:8501/mcp", "codex mcp add kartify --url http://localhost:8501/mcp",
                   "JSON-RPC: initialize, tools/list, tools/call", "mlflow.genai.register_mcp_server(server_json, tools, status)",
                   "mlflow.genai.create_mcp_access_endpoint(server_name, url, server_alias)"],
             where=["kartify/mcp_server.py", "kartify/registry.py (register_mcp)", "app.py (/mcp route)", "ui/mlflow_lab.py (MCP tab)"],
             gotcha="Raise VERSION in mcp_server.py when the tools change, or the registry keeps the old list. Matching IDs are not a "
                    "login: add authentication before using real data."),
        dict(name="MLflow Skill Registry", ver=v("mlflow"), group="LLMOps", sig="docs",
             what="A skill is a folder with a SKILL.md: instructions a coding agent loads when a task matches. The registry versions "
                  "skills and gives them aliases, like prompts.",
             why="The team's way of working travels with the project: use the support tools correctly, review traces the same way.",
             apis=["mlflow.genai.register_skill(source=folder)", "mlflow skills pull skills:/kartify-trace-review@production"],
             where=["skills/", "kartify/registry.py (register_skills)"],
             gotcha="For coding agents only: the Kartify chat agent does not load them. MLflow marks this registry as experimental."),
        dict(name="MLflow evaluation", ver=v("mlflow"), group="Testing", sig="grade",
             what="mlflow.genai.evaluate runs the agent on a golden dataset and scores each answer, with the full trace per row.",
             why="Two scorers in code check what the agent did; one LLM judge checks what it said. Run it before moving a prompt's "
                 "production alias.",
             apis=["scripts/run_eval.sh --limit 4", "mlflow.genai.create_dataset / merge_records", "@mlflow.genai.scorer",
                   "mlflow.genai.evaluate(data, scorers, predict_fn)"],
             where=["kartify/evaluate.py", "ui/mlflow_lab.py (Evaluation tab)"],
             gotcha="Tickets opened during an evaluation go to a temporary database, not to the Support desk."),
        dict(name="Optuna + Optuna Dashboard", ver=v("optuna"), group="Testing", sig="grade",
             what="Optuna records studies of trials. kartify-workflows: every workflow run (chat, A/B arm, shadow, comparison) is a "
                  "trial with three objectives - quality up, latency down, cost down - so the Pareto front shows which "
                  "patterns earn their cost. kartify-tuning: TPE searches pattern + settings on golden questions with a median pruner.",
             why="A/B tests answer 'is B better than A' on live traffic; Optuna answers 'which configuration is best' and "
                 "shows the quality/cost/latency trade-off across every pattern at once.",
             apis=["optuna.create_study(directions=[...]) + add_trial(create_trial(...))", "study.optimize(objective) + trial.report / should_prune",
                   "optuna.importance.get_param_importances", "optuna_dashboard.wsgi(storage) at /optuna"],
             where=["kartify/optuna_lab.py", "ui/admin.py (Optuna tab)", "experiments/published/optuna.journal"],
             gotcha="The dashboard imports scikit-learn + SciPy (~110 MB), so it is off on Render free; the Admin page draws its "
                    "own charts from the same journal. Version 0.21 is pinned: the /optuna prefix is added by rewriting its bundle."),
        dict(name="LangWatch Scenario", ver=v("langwatch-scenario"), group="Testing", sig="grade",
             what="Agent simulation testing: a UserSimulatorAgent (an LLM playing the customer from a persona) talks to your "
                  "agent through an AgentAdapter; a JudgeAgent grades the conversation against criteria (calling a "
                  "finish_test tool); scripts can mix fixed user turns, agent turns, custom assertions and judging.",
             why="Tests behaviour across turns, not strings. We add code expectations (decision, records, model calls), so "
                 "a scenario passes only when the judge AND the code agree.",
             apis=["scenario.run(name, description, agents, script, max_turns, set_id)", "scenario.AgentAdapter.call(AgentInput)",
                   "UserSimulatorAgent(model, api_base, api_key)", "JudgeAgent(criteria, ...)", "scenario.user() / agent() / judge()"],
             where=["scenarios/runner.py", "scenarios/catalog.py", "scenarios/test_scenarios.py", "ui/simulator.py"],
             gotcha="The judge needs the store's simulated date in the description, or it judges dates against the real calendar. "
                    "With LANGWATCH_API_KEY set, runs also appear in LangWatch's Simulations UI."),
        dict(name="litellm", ver=v("litellm"), group="Testing", sig="bridge",
             what="A client that speaks to 100+ model providers with one OpenAI-style API; LangWatch Scenario uses it for "
                  "the simulator and the judge.",
             why="Pointed at our gateway endpoint kartify-simulator (or the Codex bridge / OpenAI), so test traffic is also "
                 "traced and budgeted.", apis=["model='openai/kartify-simulator'", "api_base=<gateway>/gateway/openai/v1"],
             where=["scenarios/results.py (model_config)"],
             gotcha="Heavy (~330 MB with Scenario): imported only when a run starts; switched off on Render's 512 MB free plan."),
        dict(name="Codex CLI (codex exec)", ver=codex_v, group="Model access", sig="server",
             what="OpenAI's coding agent CLI. `codex exec --json --output-schema` runs one non-interactive turn and streams "
                  "JSON events (agent_message, turn.completed with token usage).",
             why="Uses your ChatGPT subscription - no API key in the course. Run as a plain model: ephemeral, read-only "
                 "sandbox, empty temp dir, prompt on stdin, strict JSON schema, low reasoning effort.",
             apis=["codex exec --ephemeral --sandbox read-only --json -p notebook -m <model> --output-schema schema.json -"],
             where=["kartify/codex_cli.py", "kartify/bridge.py"],
             gotcha="A ChatGPT sign-in refuses some configured models: probe once, fall back via CODEX_MODEL_FALLBACKS "
                    "(gpt-6-sol), never edit the user's config. API-key env vars are stripped from the child process."),
        dict(name="Codex bridge (ours)", ver="kartify " + __import__("kartify").__version__, group="Model access", sig="bridge",
             what="A ~180-line stdlib HTTP server that exposes codex exec as an OpenAI-compatible /v1/chat/completions, "
                  "with response_format json_schema and EMULATED tool calling.",
             why="The gateway (and litellm) need an HTTP provider with a key; the bridge accepts only its random local token, "
                 "which only the gateway holds (encrypted). Tool calls are emulated with a strict {tool_name, "
                 "arguments_json} schema so LangWatch's judge can call finish_test.",
             apis=["POST /v1/chat/completions (messages, response_format, tools, tool_choice)", "GET /health"],
             where=["kartify/bridge.py", "kartify/services.py (start_bridge)"], gotcha="Bound to 127.0.0.1 only."),
        dict(name="Streamlit", ver=v("streamlit"), group="UI", sig="globe",
             what="Python web apps that rerun the script on every interaction; st.navigation for multi-page apps, chat "
                  "elements, st.status for live progress, st.feedback for thumbs, st.dataframe with row selection.",
             why="Six pages in pure Python. run_turn's on_step callback writes each finished node into st.status live.",
             apis=["st.navigation / st.Page", "st.chat_message / st.chat_input", "st.status", "st.feedback('thumbs')", "st.pills",
                   "st.dataframe(on_select='rerun')"],
             where=["app.py (st.App + /view route)", "kartify_ui.py (st.navigation)", "ui/*.py"],
             gotcha="Callbacks from other threads cannot touch the page: the simulator runs suites in a thread and passes "
                    "events through a queue the script thread drains."),
        dict(name="SQLite + pandas", ver=f"sqlite3 (stdlib) · pandas {v('pandas')}", group="Data", sig="docs",
             what="The course's orders table (read-only, opened with mode=ro) and our operations store (return requests, "
                  "tickets).", why="Zero infrastructure; ownership is enforced in the WHERE clause; the ops store is "
                  "separate so the agent can never modify order data.",
             apis=["sqlite3.connect('file:...?mode=ro', uri=True)", "pandas.read_sql_query"], where=["kartify/store.py"],
             gotcha="Render's free plan has no persistent disk: the ops store resets on restart (fine for a demo)."),
        dict(name="BM25 retriever (ours)", ver="pure Python", group="Data", sig="docs",
             what="Okapi BM25 over clause-level chunks of the policy markdown, with query expansion (synonyms) and an intent "
                  "prior; the refund engine's clauses are always included (decision-linked retrieval).",
             why="Clause = the unit the agent cites; exact policy terms suit lexical retrieval; no embedding model to load "
                 "on a 512 MB instance. Versions v0/v1/v2 stay runnable: MRR 0.673 → 0.756 → 0.929.",
             apis=["policy_rag.search(query, k, intent, must_include, version)", "policy_rag.evaluate(version)"],
             where=["kartify/policy_rag.py"], gotcha="Synonyms were added only for misses found by the labelled eval."),
        dict(name="Docker + Render", ver="python:3.12-slim · render.yaml", group="Deployment", sig="server",
             what="A non-root image that binds $PORT with a /_stcore/health check; a Render Blueprint creating a free web "
                  "service with MLflow and its AI Gateway inside.", why="Same code, model route chosen by environment "
                  "(auto: the built-in AI Gateway once it is ready, the API directly until then).", apis=["render.yaml: runtime docker, plan free, healthCheckPath, envVars sync:false"],
             where=["Dockerfile", "Dockerfile.mlflow", "render.yaml", "docker-compose.yml (local only)"],
             gotcha="Measured: about 420 MB for the app plus its embedded MLflow under a 512 MB limit; scenario runs off on Render."),
        dict(name="Playwright (checks)", ver=v("playwright"), group="Testing", sig="bug",
             what="Drives the real installed Chrome headlessly.", why="Every page and one full chat turn are checked in a "
                  "real browser; the deck is checked slide by slide at desktop and phone widths.",
             apis=["p.chromium.launch(channel='chrome')"], where=["scripts/ui_check.py", "deck/check_deck.py"], gotcha="-"),
    ]


# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
# 5. Code excerpts
# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
def src(obj, max_lines=80) -> str:
    lines = inspect.getsource(obj).splitlines()
    return "\n".join(lines[:max_lines]) + ("\n    ..." if len(lines) > max_lines else "")


def schemas() -> list[dict]:
    names = ["ROUTER_SCHEMA", "RESPONDER_SCHEMA", "CRITIC_SCHEMA", "REVISER_SCHEMA", "GUARD_SCHEMA", "CASE_SCHEMA"]
    return [{"name": n, "json": json.dumps(getattr(P, n), indent=1)} for n in names]


# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
# HTML
# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
KIND = {"code": ("code", "#0E7490"), "llm": ("LLM", "#7C3AED"), "tool": ("tools", "#0B8A6F"), "term": ("", "#334155")}


def graph_svg(compiled) -> str:
    n_nodes = len([n for n in NODES if not n.startswith("__")])
    parts = [f'<svg id="wf" viewBox="0 -110 1240 615" role="img" aria-label="The compiled LangGraph workflow: {n_nodes} nodes and {len(EDGES)} edges">',
             '<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
             '<path d="M0 0L10 5L0 10z" fill="currentColor"/></marker></defs>']
    for (s, d), (fn, label) in EDGES.items():
        cond = compiled[(s, d)]
        parts.append(f'<path class="edge{" cond" if cond else ""}" id="e-{s}-{d}" data-s="{s}" data-d="{d}" d="{PATHS[(s, d)]}" '
                     f'marker-end="url(#ah)"><title>{E(s)} → {E(d)}: {E(label)}{" (" + fn + ")" if fn else ""}</title></path>')
    for n, d in NODES.items():
        x, y = d["x"], d["y"]
        tag, col = KIND[d["kind"]]
        if d["kind"] == "term":
            parts.append(f'<g class="node term" data-n="{n}"><circle cx="{x}" cy="{y}" r="17" fill="{col}"/>'
                         f'<text x="{x}" y="{y + 4}" text-anchor="middle" class="tt">{E(d["title"])}</text></g>')
            continue
        parts.append(f'<g class="node" data-n="{n}" tabindex="0"><rect x="{x - 85}" y="{y - 28}" width="170" height="56" rx="12" '
                     f'style="--c:{col}"/><text x="{x}" y="{y - 3}" text-anchor="middle" class="nt">{E(d["title"])}</text>'
                     f'<text x="{x}" y="{y + 16}" text-anchor="middle" class="nk">{tag}</text></g>')
    parts.append('<circle id="dot" r="7" cx="-20" cy="-20"/></svg>')
    return "".join(parts)


def build():
    compiled = check_graph()
    rp, pk, st_rows = replays(), packages(), state_rows()
    data = {"nodes": {k: {kk: vv for kk, vv in d.items() if kk not in ("x", "y")} for k, d in NODES.items()},
            "edges": {f"{s}|{d}": {"fn": fn, "label": lb, "cond": compiled[(s, d)]} for (s, d), (fn, lb) in EDGES.items()},
            "replays": rp,
            "schemas": {s["name"]: s["json"] for s in schemas()},
            "prompts": {k: getattr(P, k) for k in ("ROUTER", "RESPONDER", "CRITIC", "REVISER", "GUARD", "CASE_WRITER")}}
    edge_rows = "".join(
        f"<tr><td><code>{E(s)}</code> → <code>{E(d)}</code></td><td>{'conditional' if compiled[(s, d)] else 'fixed'}</td>"
        f"<td><code>{E(fn) or '-'}</code></td><td>{E(lb)}</td></tr>" for (s, d), (fn, lb) in EDGES.items())
    state_html = "".join(
        f"<tr><td><code>{E(r['key'])}</code></td><td class='mono small'>{E(r['type'])}</td><td>{E(r['doc'])}</td>"
        f"<td>{', '.join(E(w) for w in r['written']) or '-'}</td><td>{', '.join(E(x) for x in r['read']) or '-'}</td></tr>" for r in st_rows)
    pk_html = "".join(
        f"""<div class="pkg" data-g="{E(p['group'])}"><div class="ph"><svg data-csig="{p['sig']}"></svg><div><h3>{E(p['name'])}</h3>
        <span class="tag">{E(p['group'])}</span><span class="tag ver">{E(p['ver'])}</span></div></div>
        <p><b>What it is.</b> {E(p['what'])}</p><p><b>Why here.</b> {E(p['why'])}</p>
        <details><summary>APIs we call · where · gotcha</summary><ul class="apis">{''.join(f'<li><code>{E(a)}</code></li>' for a in p['apis'])}</ul>
        <p class="small"><b>Where:</b> {' · '.join(f'<code>{E(w)}</code>' for w in p['where'])}</p>
        <p class="small warn"><b>Gotcha:</b> {E(p['gotcha'])}</p></details></div>""" for p in pk)
    groups = sorted({p["group"] for p in pk}, key=lambda g: [p["group"] for p in pk].index(g))
    replay_btns = "".join(f'<button data-r="{i}">{E(r["label"])}</button>' for i, r in enumerate(rp))
    engine_outcomes = ", ".join(sorted(refund_engine.OUTCOMES))
    lu_css = (KIT / "living-ui.css").read_text(encoding="utf-8")
    lu_js = (KIT / "living-ui.js").read_text(encoding="utf-8")
    sig_js = (ROOT / "tools" / "deckshell.js").read_text(encoding="utf-8")
    sig_js = sig_js[:sig_js.index("  function mark(")] + "  draw();\n})();"     # the course sigils only, then draw them

    page = TEMPLATE.format(
        lu_css=lu_css, lu_js=lu_js, graph=graph_svg(compiled), edge_rows=edge_rows, state_rows=state_html, pkgs=pk_html,
        group_btns="".join(f'<button data-g="{E(g)}">{E(g)}</button>' for g in groups), replay_btns=replay_btns,
        build_src=E(src(G.build_graph)), runturn_src=E(src(G.run_turn, 60)), critique_src=E(src(G.n_critique)),
        step_src=E(src(G.TurnTrace.step)), llmcall_src=E(src(llm.LLM.call, 40)), verify_src=E(src(agents.verify)),
        passes_src=E(src(agents.passes)), router_fns=E("\n\n".join(src(f) for f in (G.r_after_gate, G.r_after_router,
                     G.r_after_specialists, G.r_after_responder, G.r_after_critique, G.r_after_revise, G.r_after_guard))),
        rec_limit=G.RECURSION_LIMIT, max_rev=C.MAX_REVISIONS, thr=C.QUALITY_THRESHOLD, n_intents=len(P.INTENTS),
        intents=", ".join(P.INTENTS), outcomes=E(engine_outcomes), store_date=f"{C.STORE_DATE:%d %B %Y}",
        n_edges=len(EDGES) - 1, n_cond=sum(compiled.values()), n_rep=len(rp),
        data=json.dumps(data).replace("</", "<\\/"), sig_js=sig_js)
    OUT.write_text(page, encoding="utf-8")
    arch = ROOT / "docs" / "architecture" / "index.html"
    if arch.exists():
        a = arch.read_text(encoding="utf-8")
        link = ('<p id="kartify-wf-link" style="margin:10px 0;font:600 15px system-ui"><a href="../langgraph_workflow.html">'
                '→ The LangGraph workflow end to end: every node, edge, state key, prompt, schema and package, with real replays</a>'
                ' · <a href="../Kartify_Agentic_Lifecycle_Presentation.html">presentation</a></p>')
        if 'id="kartify-wf-link"' not in a:
            a = a.replace("</h1>", "</h1>" + link, 1) if "</h1>" in a else a.replace("<body>", "<body>" + link, 1)
            arch.write_text(a, encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size // 1024} KB) · {len(EDGES)} edges verified · {len(st_rows)} state keys · {len(rp)} replays")


TEMPLATE = r"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Kartify Support · the LangGraph workflow end to end</title>
<meta name="description" content="Every node, edge, state key, prompt, schema and package of the Kartify Support agent, generated from the code, with real replays.">
<style>
{lu_css}
:root{{--bg:#0b1220;--panel:#111b2e;--panel2:#16233a;--ink:#e7eef8;--muted:#9fb3c8;--line:#24344f;--accent:#f97316;--violet:#8b5cf6;--teal:#14b8a6;--ok:#22c55e;--bad:#ef4444;--gold:#f59e0b}}
body.light{{--bg:#f7f8fb;--panel:#fff;--panel2:#f1f4f9;--ink:#0f172a;--muted:#475569;--line:#dbe3ee}}
*{{box-sizing:border-box}} html{{scroll-behavior:smooth}}
body{{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 Inter,system-ui,-apple-system,Segoe UI,Roboto,sans-serif}}
canvas[data-universe="ambient"]{{position:fixed;inset:0;z-index:-1;opacity:.55}}
nav.top{{position:sticky;top:0;z-index:20;display:flex;gap:6px;align-items:center;flex-wrap:wrap;padding:10px 22px;background:color-mix(in srgb,var(--bg) 86%,transparent);backdrop-filter:blur(8px);border-bottom:1px solid var(--line)}}
nav.top b{{margin-right:10px}} nav.top a{{color:var(--muted);text-decoration:none;font-size:14px;padding:4px 9px;border-radius:8px}} nav.top a:hover{{background:var(--panel2);color:var(--ink)}}
nav.top button{{margin-left:auto}}
main{{max-width:1240px;margin:0 auto;padding:0 22px 80px}}
section{{padding:34px 0 10px;border-bottom:1px solid var(--line)}}
h1{{font-size:clamp(28px,4vw,44px);line-height:1.12;margin:0 0 12px;letter-spacing:-.02em}} h2{{font-size:28px;margin:0 0 6px}} h3{{margin:0 0 6px;font-size:18px}}
.kicker{{color:var(--accent);font-weight:800;letter-spacing:.12em;font-size:12px;text-transform:uppercase;display:flex;gap:8px;align-items:center}}
.lede{{color:var(--muted);font-size:18px;max-width:900px}} .small{{font-size:13.5px}} .muted{{color:var(--muted)}} .mono{{font-family:ui-monospace,Menlo,monospace}}
.hero{{position:relative;min-height:330px;padding:40px 0 20px;overflow:hidden}} .hero canvas{{position:absolute;inset:0;width:100%;height:100%;z-index:0}} .hero>*:not(canvas){{position:relative;z-index:1}}
.stat{{display:flex;gap:12px;flex-wrap:wrap;margin:18px 0}} .stat>div{{flex:1;min-width:140px;background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:12px 14px}}
.stat b{{display:block;font-size:28px;color:var(--accent)}} .stat span{{color:var(--muted);font-size:13px}}
.grid2{{display:grid;grid-template-columns:1fr 1fr;gap:16px}} .grid3{{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}} .grid2>*,.grid3>*{{min-width:0}}
.card{{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:14px 16px}}
pre{{background:#0a1020;color:#d6e2f0;border:1px solid var(--line);border-radius:12px;padding:12px 14px;overflow:auto;font-size:12.8px;line-height:1.5;max-height:520px}}
code{{font-family:ui-monospace,Menlo,monospace;font-size:.92em;background:var(--panel2);padding:1px 5px;border-radius:5px}} pre code{{background:none;padding:0}}
table{{width:100%;border-collapse:collapse;font-size:14px}} th,td{{text-align:left;padding:7px 9px;border-bottom:1px solid var(--line);vertical-align:top}} th{{color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.06em}}
.tablewrap{{overflow-x:auto;border:1px solid var(--line);border-radius:12px;background:var(--panel)}}
button{{background:var(--panel2);color:var(--ink);border:1px solid var(--line);border-radius:10px;padding:7px 12px;font:inherit;font-size:14px;cursor:pointer}}
button:hover{{border-color:var(--accent)}} button.on{{background:var(--accent);color:#111;border-color:var(--accent)}}
.btns{{display:flex;flex-wrap:wrap;gap:7px;margin:10px 0}}
.tag{{display:inline-block;font-size:11.5px;font-weight:700;padding:2px 8px;border-radius:999px;border:1px solid var(--line);color:var(--muted);margin:2px 5px 2px 0}} .tag.ver{{color:var(--teal);border-color:var(--teal)}}
.warn{{color:var(--gold)}}
/* graph */
.wfwrap{{display:grid;grid-template-columns:minmax(0,2.2fr) minmax(300px,1fr);gap:16px;align-items:start}}
#wf{{width:100%;background:var(--panel);border:1px solid var(--line);border-radius:16px;color:#64748b}}
#wf .edge{{fill:none;stroke:#64748b;stroke-width:2;opacity:.7;transition:all .25s}} #wf .edge.cond{{stroke-dasharray:6 5}}
#wf .edge.hot{{stroke:var(--accent);opacity:1;stroke-width:3.4;color:var(--accent);stroke-dasharray:8 6;animation:dash 1s linear infinite}}
#wf .edge.dim,#wf .node.dim{{opacity:.22}}
@keyframes dash{{to{{stroke-dashoffset:-28}}}}
#wf .node rect{{fill:var(--panel2);stroke:var(--c);stroke-width:2.4;transition:all .25s}} #wf .node{{cursor:pointer}}
#wf .node:hover rect,#wf .node.sel rect{{fill:color-mix(in srgb,var(--c) 22%,var(--panel2))}}
#wf .node.lit rect{{fill:color-mix(in srgb,var(--c) 45%,var(--panel2));stroke-width:4;filter:drop-shadow(0 0 10px var(--c))}}
#wf .nt{{fill:var(--ink);font-weight:800;font-size:15px}} #wf .nk{{fill:var(--muted);font-size:11.5px;text-transform:uppercase;letter-spacing:.1em}} #wf .tt{{fill:#fff;font-size:8.5px;font-weight:800}}
#dot{{fill:var(--accent);filter:drop-shadow(0 0 6px var(--accent))}}
#panel{{position:sticky;top:64px;max-height:calc(100vh - 80px);overflow:auto}}
#panel h3{{display:flex;gap:8px;align-items:center}} #panel dl{{display:grid;grid-template-columns:96px 1fr;gap:4px 10px;font-size:13.5px;margin:10px 0}} #panel dt{{color:var(--muted)}}
.legend span{{margin-right:14px;font-size:13px;color:var(--muted)}} .sw{{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:5px;vertical-align:-1px}}
/* replay */
#rlog .st{{display:grid;grid-template-columns:22px 120px 1fr 60px;gap:8px;padding:6px 0;border-bottom:1px dashed var(--line);font-size:13.5px;opacity:.25;transition:opacity .3s}}
#rlog .st.on{{opacity:1}} .bubble{{border-radius:12px;padding:9px 12px;margin:6px 0}} .bu{{background:color-mix(in srgb,#3b82f6 18%,var(--panel2))}} .ba{{background:color-mix(in srgb,var(--accent) 16%,var(--panel2))}}
.callx{{margin:4px 0 0 30px;font-size:12.5px;color:var(--muted)}}
/* packages */
.pkgs{{display:grid;grid-template-columns:repeat(auto-fill,minmax(330px,1fr));gap:14px}}
.pkg{{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:14px 16px}} .pkg .ph{{display:flex;gap:12px;align-items:center;margin-bottom:6px}}
.pkg .ph svg{{width:40px;height:40px;flex:none}} .pkg p{{margin:6px 0;font-size:14.5px}} .apis{{margin:6px 0;padding-left:18px;font-size:13px}}
details summary{{cursor:pointer;color:var(--accent);font-size:14px;margin-top:6px}}
.seq{{display:grid;grid-template-columns:repeat(7,1fr);gap:0;font-size:12.5px;border:1px solid var(--line);border-radius:12px;overflow:hidden;background:var(--panel)}}
.seq .h{{font-weight:800;padding:8px;border-bottom:1px solid var(--line);background:var(--panel2);text-align:center}}
.seq .c{{padding:6px 8px;border-bottom:1px dashed var(--line);border-right:1px dashed var(--line);min-height:34px}} .seq .c.a{{background:color-mix(in srgb,var(--accent) 14%,transparent)}}
@media(max-width:900px){{.wfwrap,.grid2,.grid3{{grid-template-columns:1fr}} #panel{{position:static}} .seq{{font-size:11px}}}}
</style></head><body>
<canvas data-universe="ambient" aria-hidden="true"></canvas>
<nav class="top"><b>🛒 Kartify · LangGraph workflow</b><a href="#graph">Graph</a><a href="#replay">Replays</a><a href="#state">State</a><a href="#edges">Edges</a>
<a href="#nodes">Nodes</a><a href="#loop">Critique Loop</a><a href="#turn">run_turn</a><a href="#memory">Memory</a><a href="#trace">Tracing</a><a href="#pkgs">Packages</a>
<a href="patterns/index.html">Patterns ↗</a><a href="architecture/index.html">Architecture ↗</a><a href="Kartify_Agentic_Lifecycle_Presentation.html">Deck ↗</a>
<button onclick="document.body.classList.toggle('light')">◐ Theme</button></nav>
<main>

<section class="hero">
<canvas data-universe="hero" data-ring="input_guard,router,specialists,responder,critique,revise,guard,action,escalate,finalize" data-riders="5" aria-hidden="true"></canvas>
<div class="kicker"><svg data-csig="graph" width="22" height="22"></svg>Generated from the code · every edge verified against the compiled graph</div>
<h1>One customer turn through the Kartify LangGraph - node by node, edge by edge</h1>
<p class="lede">This page is built by <code>docs/build_workflow_doc.py</code> from <code>graph().get_graph()</code>, <code>TurnState</code>, the prompt and schema modules and the real turn records of the scenario runs. If the code changes and the page does not, the build fails.</p>
<div class="stat" data-stagger>
<div><b>10</b><span>nodes: 6 call a model, 4 are pure code</span></div><div><b>{n_edges}</b><span>edges, {n_cond} conditional</span></div>
<div><b>25</b><span>keys in TurnState</span></div><div><b>{n_intents}</b><span>router intents</span></div>
<div><b>≤ {max_rev}</b><span>Critique Loop revisions</span></div><div><b>{rec_limit}</b><span>recursion limit (computed)</span></div></div>
</section>

<section id="graph">
<div class="kicker"><svg data-csig="graph" width="20" height="20"></svg>The compiled graph</div>
<h2>Click any node; hover an edge for its condition</h2>
<p class="legend"><span><i class="sw" style="background:#7C3AED"></i>LLM sub-agent</span><span><i class="sw" style="background:#0B8A6F"></i>deterministic tools</span><span><i class="sw" style="background:#0E7490"></i>code</span><span>— fixed edge</span><span>- - conditional edge</span></p>
<div class="wfwrap"><div>{graph}
<div class="btns" id="rbtns" style="margin-top:12px"><b style="align-self:center;margin-right:4px">▶ Replay a real turn:</b>{replay_btns}</div></div>
<div class="card" id="panel"><h3>Click a node</h3><p class="muted">Each box is a function in <code>kartify/graph.py</code> that receives the <code>TurnState</code> and a <code>RunnableConfig</code> and returns only the keys it changes. Dashed arrows are decided by a router function after the node runs.</p></div></div>
</section>

<section id="replay">
<div class="kicker"><svg data-csig="trace" width="20" height="20"></svg>Real replays · from runs/scenarios/*.json</div>
<h2 id="rtitle">Pick a replay above</h2>
<div class="grid2"><div id="rconv"></div><div id="rlog"></div></div>
<p class="small muted">The dot travels the path the graph actually took; the timings, token counts, prompts and responses are the recorded ones. Model calls through <code>kartify-router</code> and <code>kartify-responder</code> include the gateway's guardrail judge time.</p>
</section>

<section id="state">
<div class="kicker"><svg data-csig="state" width="20" height="20"></svg>The shared state</div>
<h2><code>TurnState</code> - what travels through the graph</h2>
<p class="muted">A <code>TypedDict(total=False)</code>. LangGraph merges each node's returned dict into the state (last write wins per key - no reducers needed because nodes run one at a time). Written/read columns come from the node documentation and are checked against the annotations at build time.</p>
<div class="tablewrap"><table><thead><tr><th>key</th><th>type</th><th>meaning</th><th>written by</th><th>read by</th></tr></thead><tbody>{state_rows}</tbody></table></div>
</section>

<section id="edges">
<div class="kicker"><svg data-csig="gate" width="20" height="20"></svg>Routing</div>
<h2>Every edge and the condition that selects it</h2>
<div class="grid2"><div class="tablewrap"><table><thead><tr><th>edge</th><th>type</th><th>router</th><th>taken when</th></tr></thead><tbody>{edge_rows}</tbody></table></div>
<div><h3>The router functions (source)</h3><pre><code>{router_fns}</code></pre>
<h3>How the graph is built</h3><pre><code>{build_src}</code></pre>
<p class="small muted">Conditional edges are declared with a <b>list</b> of possible targets (the router returns a node name). The recursion limit is computed from the longest legal path: guard → router → specialists → responder → critique → (revise → critique) × {max_rev} → guard → escalate → finalize, plus headroom = <b>{rec_limit}</b>. Week 1's unbounded retry loop is what produced <code>GraphRecursionError</code>.</p></div></div>
</section>

<section id="nodes">
<div class="kicker"><svg data-csig="docs" width="20" height="20"></svg>Node reference</div>
<h2>What each node does, reads, writes, calls - and how it fails</h2>
<div id="nodecards" class="grid2"></div>
</section>

<section id="loop">
<div class="kicker"><svg data-csig="loop" width="20" height="20"></svg>Stage 4 in code</div>
<h2>The Critique Loop: verifier (code) + critic (LLM) → reviser, bounded</h2>
<div class="grid2"><div><p>A draft passes only if <b>all</b> hold: no deterministic issue · <code>policy_ok</code> · groundedness ≥ {thr} · precision ≥ {thr} · completeness ≥ 0.7 · every claim supported. Otherwise its issues (code first, then the critic's) go to <code>revise</code>. After {max_rev} revisions <code>guard</code> keeps the best draft only if groundedness ≥ 0.9 with no code issues - else the turn is handed to a human (<code>low_quality</code>).</p>
<h3>verify() - the code half</h3><pre><code>{verify_src}</code></pre><h3>passes()</h3><pre><code>{passes_src}</code></pre></div>
<div><h3>n_critique - the node</h3><pre><code>{critique_src}</code></pre></div></div>
</section>

<section id="turn">
<div class="kicker"><svg data-csig="server" width="20" height="20"></svg>Around the graph</div>
<h2><code>run_turn()</code>: from a chat message to memory, metrics and assessments</h2>
<div class="grid3" data-stagger>
<div class="card"><h3>1 · Before</h3><p>Start the session's MLflow run (once), create a <code>TurnTrace</code>, seed the state from the <code>Session</code> (history, slots, pending), open the root span <code>kartify_turn</code> linked to the run and session.</p></div>
<div class="card"><h3>2 · During</h3><p><code>graph().stream(state, config, stream_mode="updates")</code> yields one update per finished node; each is merged into <code>final</code> and reported to the UI's <code>on_step</code> (live progress). <code>config["configurable"]</code> carries the trace and the LLM client.</p></div>
<div class="card"><h3>3 · After</h3><p>Write memory (history, slots, the new pending action), store the turn record, log per-turn metrics to the session run (step = turn) and the critic's scores, code checks and outcome as assessments on the trace.</p></div></div>
<div class="grid2"><pre><code>{runturn_src}</code></pre><div><h3>TurnTrace.step - one span + one timeline row per node</h3><pre><code>{step_src}</code></pre></div></div>
</section>

<section id="memory">
<div class="kicker"><svg data-csig="key" width="20" height="20"></svg>Memory across turns · human-in-the-loop</div>
<h2>Two turns of a return: propose, confirm, act</h2>
<div class="seq">
<div class="h">Customer</div><div class="h">input_guard</div><div class="h">router</div><div class="h">specialists</div><div class="h">responder + critique</div><div class="h">action</div><div class="h">Session memory</div>
<div class="c a">"I changed my mind, it's sealed. Can I return it?"</div><div class="c">passed</div><div class="c a">return_request · opened=no · wants=refund</div><div class="c a">D1 return_eligible · $27.02 · RR-3, RR-6…</div><div class="c a">"…Should I raise the return request?" asks_confirmation=true · PASS</div><div class="c">-</div><div class="c a">pending = create_return + decision · slots.opened=no</div>
<div class="c a">"Yes please"</div><div class="c a">YES_RE + pending → intent=confirm</div><div class="c">skipped</div><div class="c">skipped</div><div class="c">skipped</div><div class="c a">create_return_request → RR-xxxxxx (approved; &gt;$100 → pending_review)</div><div class="c a">pending cleared · history +1</div>
</div>
<p class="small muted">Turn 2 makes <b>no model call</b>. A refund above $100 is created as <code>pending_review</code> and waits on the Support desk page (human-in-the-loop #2). Slots let a later "can I get my money back?" reuse "it's sealed" from an earlier turn.</p>
</section>

<section id="trace">
<div class="kicker"><svg data-csig="trace" width="20" height="20"></svg>Observability of the graph</div>
<h2>How a graph run appears in MLflow and in the AI Gateway</h2>
<div class="grid2"><pre><code>kartify_turn [AGENT]                       root span · run_id = session run · tags outcome/intent/…
├─ node.input_guard [GUARDRAIL]
├─ node.router [AGENT]
│  └─ llm.router.classify [LLM]            messages · schema · tokenUsage · kartify.gateway_caller
├─ node.specialists [TOOL]
│  ├─ tool.fetch_order · tool.order_facts · tool.refund_engine [TOOL]
│  └─ retriever.policy_search [RETRIEVER]  clauses as documents (doc_uri = clause id)
├─ node.responder [AGENT] └─ llm.responder.draft [LLM]
├─ node.critique#1 [EVALUATOR] └─ llm.critic.verify [LLM]
├─ node.revise#1 [AGENT] … node.critique#2 …
├─ node.guard [GUARDRAIL]
└─ node.finalize [CHAIN]
assessments: groundedness · precision · completeness · policy_ok (LLM_JUDGE)
             deterministic_checks_passed · first_draft_passed · outcome (CODE)
             customer_thumbs_up (HUMAN, from the chat)

kartify-gateway experiment (one trace per model call):
gateway/kartify-router → guardrail/kartify-input-safety → judge → provider/openai/&lt;model&gt;
metadata mlflow.gateway.caller = kartify:&lt;app trace id&gt;:&lt;call id&gt;</code></pre>
<div><h3>LLM.call - one code path for gateway, Codex and OpenAI</h3><pre><code>{llmcall_src}</code></pre></div></div>
</section>

<section id="pkgs">
<div class="kicker"><svg data-csig="registry" width="20" height="20"></svg>Packages and tools</div>
<h2>What each package is, why it is here, and exactly how we use it</h2>
<p class="muted">Versions are read from the installed environment when this page is built. Policy engine outcomes: <span class="small mono">{outcomes}</span>. Store date: {store_date}. Intents: <span class="small">{intents}</span>.</p>
<div class="btns" id="gbtns"><button data-g="" class="on">All</button>{group_btns}</div>
<div class="pkgs" data-stagger>{pkgs}</div>
</section>

<section id="schemas">
<div class="kicker"><svg data-csig="docs" width="20" height="20"></svg>Contracts</div>
<h2>Strict JSON schemas and prompt templates (from <code>kartify/prompts.py</code>)</h2>
<div class="btns" id="sbtns"></div><div class="grid2"><pre><code id="schemaBox"></code></pre><pre><code id="promptBox"></code></pre></div>
</section>
</main>
<script>{lu_js}</script>
<script>
const D={data};
const $=s=>document.querySelector(s), $$=s=>[...document.querySelectorAll(s)];
const esc=x=>String(x??'').replace(/[&<>"]/g,c=>({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}}[c]));
const SCH={{router:['ROUTER_SCHEMA','ROUTER'],responder:['RESPONDER_SCHEMA','RESPONDER'],critique:['CRITIC_SCHEMA','CRITIC'],revise:['REVISER_SCHEMA','REVISER'],guard:['GUARD_SCHEMA','GUARD'],escalate:['CASE_SCHEMA','CASE_WRITER']}};
function nodeHTML(n,full){{const d=D.nodes[n];if(!d)return'';
  const list=a=>(a||[]).map(x=>`<code>${{esc(x)}}</code>`).join(' ')||'-';
  const out=Object.entries(D.edges).filter(([k])=>k.startsWith(n+'|')).map(([k,e])=>`<li><code>→ ${{esc(k.split('|')[1])}}</code> ${{esc(e.label)}}</li>`).join('');
  return `<h3>${{esc(d.title)}} <span class="tag">${{d.kind==='llm'?'LLM':d.kind}}</span></h3><p>${{esc(d.purpose)}}</p>
  ${{d.fn?`<dl><dt>function</dt><dd><code>${{esc(d.fn)}}</code></dd><dt>reads</dt><dd>${{list(d.reads)}}</dd><dt>writes</dt><dd>${{list(d.writes)}}</dd>
  <dt>model</dt><dd>${{esc(d.endpoint||'-')}}</dd><dt>schema</dt><dd>${{d.schema?`<code>${{d.schema}}</code>`:'-'}}</dd><dt>span</dt><dd>${{esc(d.span||'-')}}</dd><dt>on failure</dt><dd>${{esc(d.failure||'-')}}</dd></dl>`:''}}
  ${{out?`<b class="small">Next:</b><ul class="small">${{out}}</ul>`:''}}`;}}
function select(n){{$$('#wf .node').forEach(g=>g.classList.toggle('sel',g.dataset.n===n));$('#panel').innerHTML=nodeHTML(n,true);
  $$('#wf .edge').forEach(e=>e.classList.toggle('hot',e.dataset.s===n||e.dataset.d===n));}}
$$('#wf .node').forEach(g=>{{g.addEventListener('click',()=>select(g.dataset.n));g.addEventListener('keydown',e=>{{if(e.key==='Enter')select(g.dataset.n);}});}});
$('#nodecards').innerHTML=Object.keys(D.nodes).filter(n=>!n.startsWith('__')).map(n=>`<div class="card">${{nodeHTML(n)}}</div>`).join('');
// replays
let timer=null;
function clearLit(){{$$('#wf .node').forEach(g=>g.classList.remove('lit','dim','sel'));$$('#wf .edge').forEach(e=>e.classList.remove('hot','dim'));}}
function moveDot(path,ms){{return new Promise(res=>{{const L=path.getTotalLength(),t0=performance.now(),dot=$('#dot');
  (function f(t){{const k=Math.min(1,(t-t0)/ms),p=path.getPointAtLength(L*k);dot.setAttribute('cx',p.x);dot.setAttribute('cy',p.y);k<1?requestAnimationFrame(f):res();}})(t0);}});}}
let token=0;
async function replay(i){{const R=D.replays[i];if(!R)return;const my=++token;$$('#rbtns button').forEach((b,j)=>b.classList.toggle('on',j===i));clearLit();
  $('#rtitle').textContent=`${{R.label}} · ${{R.outcome}} · ${{R.secs.toFixed(1)}} s · ${{R.llm_calls}} model call(s)`;
  $('#rconv').innerHTML=`<p class="small muted">Scenario “${{esc(R.scenario)}}” · ${{R.customer}} · ${{R.order}} · suite ${{R.suite}}${{R.trace?` · trace <code>${{R.trace}}</code>`:''}}</p>
   <div class="bubble bu">🧑 ${{esc(R.query)}}</div><div class="bubble ba">🛒 ${{esc(R.reply)}}</div>`;
  $('#rlog').innerHTML=R.steps.map((s,k)=>`<div class="st" id="st${{k}}"><span>${{s.status==='ok'?'✅':s.status==='warn'?'⚠️':'❌'}}</span><b>${{esc(s.label)}}</b><span>${{esc(s.summary)}}
   ${{s.calls.map((c,m)=>`<div class="callx">↳ ${{esc(c.endpoint)}} · ${{esc(c.purpose)}} · ${{c.secs.toFixed(1)}} s · ${{c.tin.toLocaleString()}} in / ${{c.tout}} out ${{c.guardrail?'· 🛡️ '+esc(c.guardrail):''}}
   <details><summary>prompt · response</summary><pre><code>${{esc(c.prompt)}}</code></pre><pre><code>${{esc(c.response)}}</code></pre></details></div>`).join('')}}</span><em>${{s.dur.toFixed(1)}} s</em></div>`).join('');
  $$('#wf .node,#wf .edge').forEach(e=>e.classList.add('dim'));
  const path=['__start__',...R.steps.map(s=>s.node),'__end__'];
  for(let k=0;k<path.length;k++){{if(my!==token)return;const n=path[k];const g=$(`#wf .node[data-n="${{n}}"]`);if(g){{g.classList.remove('dim');g.classList.add('lit');}}
    const row=$('#st'+(k-1));if(k>0&&row)row.classList.add('on');
    const nx=path[k+1];if(!nx)break;const e=document.getElementById(`e-${{n}}-${{nx}}`);if(!e)continue;e.classList.remove('dim');e.classList.add('hot');
    await moveDot(e,650);if(my!==token)return;if(g)g.classList.remove('lit');}}
  $$('#wf .node').forEach(g=>{{if(path.includes(g.dataset.n))g.classList.remove('dim');}});}}
$$('#rbtns button').forEach(b=>b.addEventListener('click',()=>replay(+b.dataset.r)));
// packages filter
$$('#gbtns button').forEach(b=>b.addEventListener('click',()=>{{$$('#gbtns button').forEach(x=>x.classList.toggle('on',x===b));$$('.pkg').forEach(p=>p.style.display=!b.dataset.g||p.dataset.g===b.dataset.g?'':'none');}}));
// schemas
const sb=$('#sbtns');Object.entries(SCH).forEach(([n,[s,p]],i)=>{{const b=document.createElement('button');b.textContent=n;b.onclick=()=>{{$$('#sbtns button').forEach(x=>x.classList.toggle('on',x===b));$('#schemaBox').textContent=D.schemas[s];$('#promptBox').textContent=D.prompts[p];}};sb.appendChild(b);if(!i)b.click();}});
select('router');
</script>
<script>
/* course line sigils (from tools/deckshell.js) */
{sig_js}
</script>
</body></html>"""

if __name__ == "__main__":
    build()
