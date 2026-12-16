"""Architecture as code for Kartify Support (built with the Marvellous Architecture Docs engine).

    python <skill>/scripts/build_arch.py docs/arch_specs.py --out docs/architecture --title "Kartify Support architecture"

Stages = the course's 8-stage Agentic AI lifecycle, so `?archstage=K` shows the system as it stands after stage K+1.
"""
from archlib import Flow, Group, Node, Spec, Stage

OR, VI, TE, GR, RE, BL, PK, SL = "#EA580C", "#7C3AED", "#0E7490", "#0B8A6F", "#B4322A", "#1D4ED8", "#BE185D", "#334155"

LIFE = [
    Stage(0, "Problem framing", "Stage 1", "Customers, the order data and the policies: what the agent must answer."),
    Stage(1, "See & do", "Stage 2", "Tools with boundaries: own orders only, facts computed in code, a separate writable store."),
    Stage(2, "Think & act", "Stage 3", "LangGraph: router → specialists → responder; actions only after the customer says yes."),
    Stage(3, "Evaluation", "Stage 4", "Critic + verifier on every draft, Critique Loop, assessments on every trace."),
    Stage(4, "Safety & guardrails", "Stage 5", "MLflow AI Gateway: endpoints per role, BEFORE/AFTER guardrail judges, budget."),
    Stage(5, "Deployment", "Stage 6", "Docker → Render (the gateway calls OpenAI); locally the gateway uses your API key or the Codex bridge."),
    Stage(6, "Monitoring", "Stage 7", "MLflow traces, session runs, gateway traces, support desk, customer feedback."),
    Stage(7, "Continuous improvement", "Stage 8", "LangWatch scenarios + Prompt Registry versions close the loop."),
]


def card(id, title, body, x, y, color, w=1.7, icon=None, sub="", stage=0):
    return Node(id, icon, title, sub=sub, x=x, y=y, body=body, color=color, w=w, stage=stage)


SYSTEM = Spec(
    id="01-kartify-system",
    title="Kartify Support - multi-agent order assistant with an AI Gateway, MLflow and scenario testing",
    subtitle="Decisions in code, words from the model, every call through named gateway endpoints with guardrails, every turn traced.",
    cols=9.2, rows=5.4, stages=LIFE,
    groups=[
        Group("app", "Streamlit app · Docker (Render free web service or local)", 0.95, 0.0, 4.25, 3.1, style="cluster", stage=1, icon="python"),
        Group("mlf", "MLflow 3 server", 5.2, 0.0, 6.85, 3.1, style="region", stage=3),
        Group("prov", "Model providers", 7.95, 0.35, 8.25, 2.75, style="logic", stage=4),
        Group("qa", "Quality loop", 0.95, 4.35, 6.85, 4.85, style="logic", stage=6),
    ],
    nodes=[
        Node("cust", "user", "Customer", sub="chat UI", x=0.0, y=0.6, stage=0),
        Node("spec", "users", "Support specialist", sub="Support desk", x=0.0, y=3.1, stage=6),
        card("ui", "Streamlit pages", ["chat · simulator · desk", "policies · observability", "MLflow lab · lifecycle"], 1.25, 0.6, OR, w=1.55, stage=1),
        card("graph", "LangGraph workflow", ["input guard → router", "specialists → responder", "critique ⇄ revise → guard", "action · escalate"], 3.05, 0.6, VI, w=1.75, stage=2),
        card("tools", "Specialist tools (code)", ["order facts (date maths)", "refund engine · RR/SD/WR/PC", "policy BM25 retriever"], 3.05, 1.85, GR, w=1.75, stage=1),
        Node("orders", "generic-db", "Orders (SQLite)", sub="read-only · own orders", x=2.6, y=3.1, stage=0),
        Node("ops", "generic-db", "Ops store", sub="requests · cases", x=3.6, y=3.1, stage=2),
        card("gw", "AI Gateway", ["kartify-router · BEFORE guard", "kartify-responder · AFTER guard", "kartify-critic · judge · simulator", "budget $20/day → 429"], 5.55, 0.55, RE, w=1.7, stage=4),
        card("track", "Tracking & registry", ["trace per turn + assessments", "run per session / suite", "Prompt Registry (versions)"], 5.55, 2.3, TE, w=1.7, stage=3),
        Node("bridge", "server", "Codex bridge", sub="local · tool-call emulation", x=8.1, y=0.65, stage=5),
        Node("openai", "internet", "OpenAI API", sub="Render route", x=8.1, y=2.35, stage=5),
        card("lw", "LangWatch Scenario", ["17 scenarios · simulator + judge", "code expectations"], 1.25, 4.6, PK, w=1.9, stage=7),
        card("res", "Suite results", ["runs/scenarios/*.json", "kartify-scenarios runs"], 4.4, 4.6, SL, w=1.7, stage=7),
    ],
    flows=[
        Flow(1, "cust", "ui", "The customer picks their order and asks a question in the chat", packet="question", stage=0),
        Flow(2, "ui", "graph", "Each message runs one turn of the LangGraph workflow with the session's memory", packet="turn", stage=2),
        Flow(3, "graph", "tools", "The router's plan calls specialist tools: facts, policy decision, policy clauses", packet="plan", stage=1, sp="b", dp="t"),
        Flow(4, "tools", "orders", "Order lookup is scoped to the signed-in customer in the SQL itself", packet="SQL", stage=1, sp="b", dp="t", so=-40),
        Flow(5, "graph", "gw", "Router, responder, critic and reviser call named gateway endpoints (OpenAI format)", packet="prompt", stage=4, so=-12, do=-12),
        Flow(6, "gw", "bridge", "Locally the gateway's provider can be the Codex bridge (your ChatGPT subscription)", packet="codex exec", stage=5, so=-14),
        Flow(7, "gw", "openai", "On Render the same endpoints point at OpenAI - the app code does not change", packet="API", stage=5, dashed=True, so=14, sp="r", dp="l", via=7.2),
        Flow(8, "tools", "ops", "After the customer says yes, the action tool writes the return request or case", packet="request", stage=2, sp="b", dp="t", so=40),
        Flow(9, "graph", "track", "Every turn is an MLflow trace (node, LLM, tool, retriever spans) with quality assessments", packet="trace", stage=3, sp="r", dp="l", via=4.5, so=14, do=-14),
        Flow(10, "gw", "track", "The gateway writes its own trace per call, with guardrail spans, token usage and cost", packet="usage", stage=4, sp="b", dp="t", dashed=True),
        Flow(11, "ops", "spec", "Refunds above $100 and escalated cases wait for a specialist on the Support desk", packet="approve", stage=6, sp="b", dp="b", via=3.78, dashed=True),
        Flow(12, "lw", "ui", "Scenario tests drive the same agent with simulated customers and grade it", packet="simulate", stage=7, sp="t", dp="b"),
        Flow(13, "lw", "res", "Results land in JSON and an MLflow suite run, so every change is compared with the last", packet="pass rate", stage=7),
    ],
)

WORKFLOW = Spec(
    id="02-turn-workflow",
    title="One customer turn: the LangGraph workflow and its sub-agents",
    subtitle="Code decides (guards, facts, policy engine, verifier); the model routes, writes, critiques and revises. Every arrow is a graph edge.",
    cols=9.0, rows=4.4,
    nodes=[
        card("in", "input_guard", ["code · regex + ownership", "injection · other order", "yes/no to pending"], 0.2, 0.55, TE, w=1.45),
        card("rt", "router", ["LLM · kartify-router", "intent + slots + sentiment", "BEFORE guardrail"], 1.95, 0.55, VI, w=1.5),
        card("sp", "specialists", ["order_facts F1..Fn", "refund_engine D1", "policy_search RR-3…", "auto case K1"], 3.75, 0.55, GR, w=1.55),
        card("rs", "responder", ["LLM · kartify-responder", "evidence pack only", "AFTER guardrail"], 5.6, 0.55, OR, w=1.5),
        card("cr", "critique#n", ["code verifier: $, dates, IDs", "LLM critic: claim by claim", "pass = all supported"], 7.45, 0.55, RE, w=1.6),
        card("rv", "revise#n", ["LLM · fixes only the issues", "max 2 rounds"], 7.45, 2.45, OR, w=1.6),
        card("gd", "guard", ["best draft if budget spent", "local LLM guard (no gateway)", "repetition check"], 5.6, 2.45, TE, w=1.5),
        card("fin", "finalize", ["reply + citations", "pending confirmation?", "chat ends?"], 3.75, 2.45, SL, w=1.55),
        card("act", "action", ["customer said yes", "create return / replacement", "/ warranty request"], 1.95, 2.45, BL, w=1.5),
        card("esc", "escalate", ["LLM case writer", "ticket for a specialist", "angry · blocked · low quality"], 0.2, 2.45, PK, w=1.45),
    ],
    flows=[
        Flow(1, "in", "rt", "Code checks first: empty, injection, other customers' orders, or a yes/no to a pending question", packet="query"),
        Flow(2, "rt", "sp", "The router classifies intent and slots; the plan picks which specialists run", packet="intent"),
        Flow(3, "sp", "rs", "Facts, the policy decision and the clauses become one evidence pack with IDs", packet="evidence"),
        Flow(4, "rs", "cr", "The responder drafts from the evidence only, citing IDs", packet="draft"),
        Flow(5, "cr", "rv", "A failed check sends the critic's and verifier's issues to the reviser", packet="issues", color=RE, sp="b", dp="t", so=-20, do=-20),
        Flow(6, "rv", "cr", "The revised draft is checked again (Critique Loop, at most twice)", packet="draft v2", sp="t", dp="b", so=20, do=20),
        Flow(7, "cr", "gd", "A passing draft (or the best draft, if good enough) goes to the guard", packet="pass", color=GR, sp="b", dp="r", so=-40),
        Flow(8, "gd", "fin", "Safe replies are finalised with their citations and any pending confirmation", packet="reply"),
        Flow(9, "rt", "act", "\"Yes\" to a pending question runs the action tool - no model call", packet="yes", color=BL, sp="b", dp="t", so=24, do=24),
        Flow(10, "act", "fin", "The confirmation reply quotes the new request ID and its status", packet="RR-…", via=2.85),
        Flow(11, "rt", "esc", "Angry customers or a request for a person go straight to escalation", packet="human", color=PK, sp="b", dp="t", via=1.55, so=-24),
        Flow(12, "gd", "esc", "Blocked or low-quality replies are handed over too, never shown", packet="handover", color=RE, dashed=True, sp="b", dp="b", via=3.25),
    ],
)

GATEWAY = Spec(
    id="03-gateway-guardrails",
    title="The MLflow AI Gateway: one name per role, guardrails run in the gateway",
    subtitle="The app never holds a provider key. Guardrail judges are MLflow judges the gateway itself runs before and after the model.",
    cols=8.4, rows=3.9,
    groups=[Group("srv", "MLflow server · AI Gateway", 1.6, 0.0, 5.9, 3.0, style="region")],
    nodes=[
        card("app", "Kartify agent", ["router · responder", "critic · reviser", "X-MLflow-Gateway-Caller"], 0.0, 0.9, VI, w=1.45),
        card("ep", "Endpoint kartify-router", ["usage tracking on", "experiment kartify-gateway"], 2.0, 0.4, RE, w=1.6),
        card("gin", "BEFORE guardrail", ["kartify-input-safety", "judge: injection / data fishing", "VALIDATION → 400"], 3.85, 0.4, RE, w=1.65),
        card("ep2", "Endpoint kartify-responder", ["budget $20/day → 429"], 2.0, 2.2, OR, w=1.6),
        card("gout", "AFTER guardrail", ["kartify-output-safety", "judge: bank/OTP asks, abuse, leaks"], 3.85, 2.2, OR, w=1.65),
        card("jd", "Endpoint kartify-judge", ["used by the judges", "no guardrails (no recursion)"], 5.6, 1.3, SL, w=1.6),
        Node("prov", "server", "Provider", sub="Codex bridge / OpenAI", x=7.6, y=1.3),
    ],
    flows=[
        Flow(1, "app", "ep", "The router calls kartify-router with the customer's words as the only user message", packet="intake"),
        Flow(2, "ep", "gin", "The BEFORE guardrail judges the customer message before any model sees it", packet="screen"),
        Flow(3, "gin", "jd", "Each guardrail is an MLflow judge that calls kartify-judge", packet="judge", sp="r", dp="t"),
        Flow(4, "jd", "prov", "Judges and endpoints share the provider behind the secret (bridge token or API key)", packet="call"),
        Flow(5, "app", "ep2", "Customer-facing text (drafts, revisions) goes through kartify-responder", packet="draft", sp="b", dp="l"),
        Flow(6, "ep2", "gout", "The model's reply is checked by the AFTER guardrail before it is returned", packet="check"),
        Flow(7, "gout", "jd", "...again judged through kartify-judge", packet="judge", sp="r", dp="b"),
        Flow(8, "gin", "app", "A block returns HTTP 400: the app answers with a safe refusal or a hand-over", packet="blocked", color=RE, dashed=True, sp="t", dp="t", via=-0.8),
    ],
)

SCENARIOS = Spec(
    id="04-scenario-testing",
    title="Scenario testing with LangWatch Scenario: simulated customers, an LLM judge and code expectations",
    subtitle="Scripted scenarios replay exact messages; simulated ones let an LLM play the customer. Both are graded twice.",
    cols=8.6, rows=3.4,
    nodes=[
        card("cat", "Scenario catalogue", ["17 scenarios · 7 categories", "real orders · lifecycle stage", "criteria + expectations"], 0.1, 1.2, PK, w=1.6),
        card("sim", "UserSimulatorAgent", ["LLM plays the customer", "persona from description"], 2.1, 0.2, VI, w=1.6),
        card("ag", "KartifyAdapter", ["one Session per scenario", "the real LangGraph agent"], 4.1, 1.2, OR, w=1.6),
        card("jd", "JudgeAgent", ["LLM grades each criterion", "tool call: finish_test"], 2.1, 2.3, RE, w=1.6),
        card("ex", "Expectations (code)", ["outcome · decision", "records created · model calls"], 6.1, 0.2, GR, w=1.6),
        card("out", "Results", ["JSON per suite", "MLflow kartify-scenarios", "LangWatch UI (with API key)"], 6.1, 2.3, SL, w=1.6),
    ],
    flows=[
        Flow(1, "cat", "sim", "Each scenario gives the simulator a persona and situation (or scripted messages)", packet="persona", sp="t", dp="l"),
        Flow(2, "sim", "ag", "Simulated customer messages go to the real agent, turn by turn", packet="message", bidir=True, sp="r", dp="t"),
        Flow(3, "ag", "jd", "The whole conversation is handed to the judge", packet="transcript", sp="l", dp="t"),
        Flow(4, "ag", "ex", "Code checks what the agent did: decision, records, model calls", packet="state", sp="r", dp="l"),
        Flow(5, "jd", "out", "Verdicts per criterion and the expectation results are stored together", packet="verdict", via=4.1, so=10),
        Flow(6, "ex", "out", "A scenario passes only if both the judge and the code agree", packet="pass?", sp="b", dp="t"),
    ],
)

SPECS = [SYSTEM, WORKFLOW, GATEWAY, SCENARIOS]
