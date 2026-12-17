# 🛒 Kartify Support

**A multi-agent customer-support assistant for an online retailer: it answers order, delivery, return, refund,
warranty and payment questions, decides eligibility in code, checks every answer before it is sent, runs its
models through an AI Gateway with guardrails, traces every turn in MLflow, and is tested by simulated customers.**

Built as the case study of the GL-LLMOps course (Week 1, "Kartify order query assistant"). It follows the course's
**8-stage Agentic AI lifecycle**: problem framing → what the agent can see and do → how it thinks and acts →
evaluation → safety and guardrails → deployment → monitoring → continuous improvement.

![Kartify architecture](docs/architecture/svg/01-kartify-system.svg)

| | |
| --- | --- |
| 🧠 **Sub-agents on LangGraph** | Router → specialist tools (order facts, policy engine, policy retriever) → responder → critic ⇄ reviser → guard, plus action and escalation branches. Each has one job and a strict JSON schema |
| ⚖️ **Returns and refunds, decided in code** | A deterministic policy engine covers returns, refunds, replacements, warranty, cancellations, lost parcels and failed payments. Every decision cites policy clauses (`RR-3`, `SD-4`, …) from an original policy library |
| ✅ **Accuracy and groundedness** | Facts and date maths are computed in code; replies cite evidence IDs; a code verifier and a Chain-of-Verification critic check every draft; a bounded **Critique Loop** revises and keeps the best draft |
| 🧑‍💼 **Human-in-the-loop** | The customer confirms before a request is created; refunds above $100 wait for a specialist on the Support desk; escalations come with an AI-written hand-over summary |
| 🛰️ **MLflow AI Gateway** | One endpoint per role, **BEFORE/AFTER guardrails** (MLflow judges run by the gateway), a budget policy, and usage traces. The app never holds a provider key |
| 📈 **MLflow tracing** | One trace per turn (node, LLM, tool and retriever spans), quality assessments on every trace, one run per session or test suite, and a Prompt Registry |
| 🧪 **LangWatch Scenario tests** | 17 scenarios: a simulated customer talks to the agent, and an LLM judge plus code expectations grade it. Latest full suite: **17/17** |
| 🧩 **Ten workflow patterns, chosen in Admin** | Critique loop (default), single pass, self-consistency, researcher → writer → critic, expert ensemble, debate, graph of thoughts, Reflexion, Voyager skill library and skill builder. Same evidence, same grader, so they compare fairly |
| 🧪 **A/B, canary and shadow tests** | Sticky per-session arms, fixed split, canary ramp with auto-rollback, or a Thompson-sampling bandit; z-test, Welch t, bootstrap and Bayesian P(B>A), sample-ratio check and a power calculator; shadow runs on real traffic with no side effects |
| 🎯 **Optuna** | Every workflow run is a trial in a 3-objective study (quality, latency, cost) with a Pareto front; a TPE study tunes pattern + settings with pruning; the Optuna Dashboard at `/optuna` |
| 🕘 **Chat history** | Every chat is saved: read an earlier one again with every detail and its workflow comparisons, or continue it where it stopped |
| 💻 **Streamlit app** | Customer chat, Scenario simulator, Observability, Support desk, Policy library, Admin (workflows & experiments), MLflow lab, Agentic lifecycle, and Docs (generated docs, also served as real pages at `/view/`) |
| ☁️ **Render-ready** | Dockerfile + `render.yaml` Blueprint for one free web service, with MLflow built in at `/mlflow/`. App + MLflow use about 420 MB of the 512 MB limit |

## Quick start

```bash
git clone https://github.com/abhikanap/Kartify.git && cd Kartify
scripts/run_all.sh
```

That one command takes about 3 minutes. It:

1. creates `.venv` (Python 3.12) and installs the packages;
2. chooses how to reach a model and starts the local stack;
3. runs the offline tests and the retrieval eval;
4. rebuilds the docs;
5. checks the app in a real browser;
6. starts the app and opens it in your browser.

| URL | What |
| --- | --- |
| <http://localhost:8501> | the app |
| <http://localhost:8501/view/> | the docs as pages: LangGraph workflow, architecture, presentation |
| <http://127.0.0.1:5055> | MLflow: traces, runs, AI Gateway, guardrails, prompts |

Run the scenario tests when you want them; they take about 6 minutes, with live progress:

```bash
scripts/run_scenarios.sh              # all 17   (--quick for 3, or name scenarios: lost-parcel kettle-opened-fee)
scripts/run_all_with_scenarios.sh     # or everything + scenarios in one go
scripts/run_all.sh --down             # stop the app and the local stack
```

`scripts/run_all.sh --help` lists the options: `--no-app`, `--docker` (smoke-test the Render image under 512 MB),
`--open-all`, `--no-browser`, `--no-docs`, `--no-checks` and `--port`. Each step is timed and logged to `runs/run_all/`.

### Prerequisites and model access

- **Python 3.12.** [`uv`](https://docs.astral.sh/uv/) is used when installed, and downloads Python if needed.
- **A model.** The script picks the route automatically:

| Route | When | What runs |
| --- | --- | --- |
| **Codex CLI** (ChatGPT subscription, no API key) | `codex login` done with a ChatGPT account | MLflow server + a local bridge that exposes `codex exec` as an OpenAI-compatible provider + the AI Gateway with guardrails |
| **OpenAI-compatible API** | `OPENAI_API_KEY` set (and optionally `OPENAI_API_BASE`) | MLflow server + AI Gateway with the OpenAI provider |
| **Offline** | neither | Tests, docs and the UI; chat and scenarios need a model, and the app says so |

- **Optional:** Google Chrome, for the browser checks (Playwright drives your installed Chrome), and Docker, for `--docker`.

## Deploy to Render (free web service)

1. Fork or push this repository, then in Render choose **New → Blueprint** and select it. (**New → Web Service** with the
   Docker runtime works too.)
2. Enter `OPENAI_API_KEY` when Render asks for it. Add `OPENAI_API_BASE` (for example
   `https://api.openai.com/v1`) if your key belongs to an OpenAI-compatible proxy; leave it empty for OpenAI itself.
   The sidebar then says "Connected", or tells you what is wrong with the key or the address.

That is all. MLflow and its AI Gateway run inside the same service, so there is nothing else to configure:

| URL | What |
| --- | --- |
| `https://<your-app>.onrender.com/` | the app |
| `https://<your-app>.onrender.com/mlflow/` | the MLflow UI: traces, runs and quality scores. Also linked in the sidebar and on the Observability page |
| `https://<your-app>.onrender.com/view/` | the generated docs |

**After a cold start, give MLflow two to three minutes.** The page comes first and MLflow starts after it, because a free
instance has only 0.1 CPU. The sidebar says "MLflow is starting…" and changes to "tracing on" by itself. Chats work in
the meantime; they are just not traced. A minute or so later the AI Gateway is ready and chat switches to it by itself.

**The gateway makes answers slower on a free instance:** each guardrail is one more model call on 0.1 CPU. Measured under
Render's limits, an answer took 28-50 seconds through the gateway and 14-28 seconds without it. Set
`KARTIFY_EMBED_GATEWAY=off` to call the API directly; the app's own safety checks then do the job. If the gateway stops, chat
falls back to the API by itself.

Free-plan facts that shape this setup:

- 512 MB RAM and 0.1 CPU. App + MLflow use about 420 MB while chatting.
- The service sleeps after 15 minutes idle and takes about 1 minute to wake.
- There is no persistent disk, so **traces, runs and the ops store reset** on every restart, deploy or sleep.
- The scenario *runner* (LangWatch + litellm, about 330 MB) is off on Render. The Simulator page shows the suites
  published in `scenarios/published/` instead, and copies their agent sessions (runs and traces) into the container's
  MLflow the first time a suite is opened, so **"Agent session in MLflow" opens the run** instead of "Page Not Found".
- The same goes for the Admin page: A/B tests, shadow and offline comparisons and Optuna studies run locally are
  published in `experiments/published/` and loaded on start. See [Publish results](#publish-results-from-your-machine).
- The Admin page is hidden until a browser switches it on (see [Showing the Admin page](#showing-the-admin-page)).
  Set `KARTIFY_ADMIN_PASSWORD` too if visitors should not change the workflow for everyone. The Optuna Dashboard is off there (it needs about 110 MB more); the Admin page draws the same
  Optuna charts itself.

`/mlflow/` is public, like the app, and **read-only**: nobody can create, change or delete anything through it, call a
model through the gateway, or read the stored key. It does
show what visitors typed into the chat, so don't enter personal data in a public demo.

### Keep traces, or use your own MLflow

Set `MLFLOW_TRACKING_URI` in the Render dashboard to a server you run. It takes priority and the embedded one stays off.
If that server is asleep or still starting, the app keeps trying and tracing switches on when it answers. MLflow has no
login by default, so protect a public server, above all before configuring its AI Gateway with your model key.

### MLflow does not show up?

| The sidebar says | Meaning | What to do |
| --- | --- | --- |
| tracing on | Working | Open **MLflow UI** |
| MLflow is starting… | Normal for a few minutes after a start | Wait; it changes by itself |
| tracing off | The deployed version is older than this feature, or `KARTIFY_EMBED_MLFLOW` is `off` | Pull the latest `main` and redeploy; remove the variable |
| OpenAI API, not MLflow AI Gateway | The gateway is still starting, or `KARTIFY_LLM_MODE` is `openai` from an older setup | Wait; or set `KARTIFY_LLM_MODE` to `auto` |
| MLflow stopped | It crashed several times | Open **Observability** for the reason; redeploy |

Locally in containers: `OPENAI_API_KEY=... docker compose up --build` runs the app on :8501 and MLflow on :5050.

## MLflow lab: try each feature

The **MLflow lab** page shows what MLflow does in this app, with something to try in each tab. It works locally and on Render.

| Feature | What Kartify does with it | Try it |
| --- | --- | --- |
| **AI Gateway** | One endpoint per role. The app sends only the endpoint's name; MLflow holds the provider key, encrypted | See the exact request the app sent: no key in it |
| **Guardrails** | An LLM judge BEFORE the router and one AFTER the responder, plus a daily budget | Send a prompt injection, or make the model ask for a card number |
| **Prompt Registry** | The agent loads the version with the alias `production`. Every trace records the versions it used | Add a version in MLflow, move the alias, chat again after 30 seconds |
| **MCP Registry** | Lists Kartify's own MCP server, served by the app at `/mcp`: three read-only tools | `claude mcp add --transport http kartify http://localhost:8501/mcp` |
| **Skill Registry** | Two skills in `skills/` for coding agents: use the support tools, review the traces | `mlflow skills pull skills:/kartify-trace-review@production` |
| **Evaluation** | A golden dataset, two scorers in code and one LLM judge | `scripts/run_eval.sh --limit 4` |

- If a registry prompt loses one of its `{{variables}}`, the agent uses the prompt in the code.
- How to connect an agent to `/mcp` is in the next section.
- MLflow marks the MCP and Skill registries as experimental.

## Use Kartify's tools from your own agent (MCP)

MCP is a standard way for an AI agent to find and call tools. The app serves an MCP server at `/mcp`, so Claude Code, Codex,
VS Code or your own agent gets the same facts and decisions as the Kartify chat. No key or sign-in is needed.

| Where the app runs | Address |
| --- | --- |
| Locally | `http://localhost:8501/mcp` |
| Render | `https://<your-app>.onrender.com/mcp` |

| Tool | Returns | Arguments |
| --- | --- | --- |
| `get_order_facts` | Status, dates and amounts of one order | `customer_id`, `order_id` |
| `check_eligibility` | The decision on a return, refund, replacement, warranty, cancellation, delivery or payment question, with its clauses | `customer_id`, `order_id`, `request`; optional `reason`, `item_opened` |
| `search_policy` | The policy clauses that best match a question | `query`; optional `k` (1-8) |

### Connect a client

Start the app first (`scripts/run_all.sh`, or `streamlit run app.py`). For Render, use the address from the table.

```bash
claude mcp add --transport http kartify http://localhost:8501/mcp      # Claude Code; check with: claude mcp list
codex mcp add kartify --url http://localhost:8501/mcp                  # Codex CLI;   check with: codex mcp list
```

VS Code: create `.vscode/mcp.json`:

```json
{ "servers": { "kartify": { "type": "http", "url": "http://localhost:8501/mcp" } } }
```

Then ask your agent, for example: *"Use the kartify tools. Customer C1010, order O40327: the chair arrived with a broken wheel.
Can they get a replacement? Cite the clause IDs."* It should answer yes and cite `RR-5`.

Without an agent, use the **MCP** tab of the MLflow lab, or `curl`:

```bash
curl -s http://localhost:8501/mcp -H 'Content-Type: application/json' -d '{"jsonrpc":"2.0","id":1,"method":"tools/call",
  "params":{"name":"check_eligibility","arguments":{"customer_id":"C1010","order_id":"O40327","request":"replacement","reason":"defective"}}}'
```

### Three MCP pieces, three jobs

| Piece | Job |
| --- | --- |
| **Kartify's MCP server** (`/mcp`) | Gives agents the order and policy tools |
| **MLflow's MCP Registry** | The catalogue: lists the server, its version, tools and address. In MLflow, open **AI Registry**. It does not run the tools |
| **MLflow's own MCP server** | Lets a coding agent search and read your traces. It can also change them, for example delete traces, so connect it only to an MLflow you own |

Connect MLflow's own server to the local stack (needs [`uv`](https://docs.astral.sh/uv/)):

```bash
claude mcp add mlflow -e MLFLOW_TRACKING_URI=http://127.0.0.1:5055 -- uvx --from "mlflow[mcp]==3.18.0" mlflow mcp run
```

Two skills go with them: `kartify-support-tools` for the first server and `kartify-trace-review` for the last. With the local stack running:

```bash
MLFLOW_TRACKING_URI=http://127.0.0.1:5055 .venv/bin/mlflow skills pull skills:/kartify-support-tools@production --destination .claude/skills/kartify-support-tools
```

### Good to know

- The tools only read. Creating a return still needs the chat, the customer's "yes" and, above $100, a human.
- An order is returned only when the customer ID and order ID match. That is not a login: anyone who knows both can read the order.
  It suits this synthetic dataset; add authentication before using real data.
- Each call is a trace in MLflow (`mcp.check_eligibility`, ...) while tracing is on.
- To add a tool, describe it in `TOOLS` and handle it in `call_tool`, both in `kartify/mcp_server.py`, and raise `VERSION` there. The
  registry gets the new version the next time the stack starts.
- "Connection refused" means the app is not running. `405` in a browser is normal: the address only answers MCP clients.

## How a turn works

```text
input_guard ─► router ─► specialists ─► responder ─► critique ⇄ revise ─► guard ─► finalize
  (code)        (LLM)    facts · policy     (LLM)     verifier + critic   best-of    reply + citations
     │            │      engine · BM25                (code)   (LLM)      safety
     │            │                 └─► compose: any other workflow pattern (Admin) ─► guard
     │            ├─ "yes" to a pending question ─► action (creates the request, 0 model calls)
     │            └─ angry / "a real person" ─► escalate (case writer + ticket)
     └─ injection · another customer's order · thanks/bye ─► finalize (0 model calls)
```

The full, interactive walkthrough is [`docs/langgraph_workflow.html`](docs/langgraph_workflow.html). It is generated
from the code and covers every node, edge, state key, prompt, schema and package, with real replays. Open it in the
app under **Docs**, or at `/view/langgraph_workflow.html`. Also see the
[architecture](docs/architecture/index.html) and the
[presentation](docs/Kartify_Agentic_Lifecycle_Presentation.html), 31 slides organised by lifecycle stage.

## Workflow patterns, A/B tests, shadow tests and Optuna (Admin page)

The safety-critical part of a turn never changes: the guards, the router, the policy engine that decides in code, the
actions that create requests, and the escalation. What a **workflow pattern** changes is how the reply is written from
the evidence pack. Every pattern is graded by the same critic and code verifier, so they can be compared fairly.
Patterns other than the critique loop run in the graph's `compose` node ([`kartify/patterns.py`](kartify/patterns.py)).

| Pattern | Family (design-pattern taxonomy) | How it writes the reply | Calls |
| --- | --- | --- | --- |
| Critique loop *(default)* | Learning & reflection | responder → critic ⇄ reviser, bounded, best draft kept | 2-6 |
| Single pass | Foundation | one draft, graded once (the natural A/B control) | 2 |
| Self-consistency | Reasoning | N drafts from different angles, each graded, best wins | 2N |
| Researcher → writer → critic | Multi-agent team | a brief (need, key points, must-say, avoid), then a draft, one fix | 3-5 |
| Expert ensemble | Multi-agent / mixture of agents | policy, logistics and customer-care experts in parallel, an aggregator writes | 5 |
| Debate | Consensus | customer advocate vs policy guardian, a rebuttal round, a judge-writer | 4-6 |
| Graph of thoughts | Search & exploration | generate thoughts, score and merge them as a graph, aggregate, refine | 4-5 |
| Reflexion | Learning (episodic) | lessons from earlier failures guide the draft; a failure writes a new lesson | 2-4 |
| Voyager skill library | Learning (lifelong) | verified replies become skills (template + checklist); retrieved and applied | 2-3 |
| Skill builder (SOP) | Learning (procedural) | builds a step-by-step procedure per intent and decision, then follows it | 2-3 |

### Learn each pattern: [`docs/patterns/`](docs/patterns/index.html)

Every pattern has its own page, built from real runs on every golden question
([`docs/patterns/index.html`](docs/patterns/index.html) compares them all). A pattern page has:

- the idea, where it comes from (paper) and how Kartify runs it, step by step;
- an interactive flow: click a node for what it does, its prompt and what it did in the selected run;
- **replays** of every run with filters (question, intent, passed or failed, cold or warm memory, text in the reply).
  The dot moves through the flow as the steps happened. Each step shows its detail: the thought graph (graph of
  thoughts), the expert views, the debate positions, the research brief, the lessons, skills and SOPs;
- every graded draft with its scores and issues, every model call with its prompt and response, and the same question
  answered by the critique loop and single pass for comparison;
- a results table, what the learning patterns stored in memory, a field guide (strengths, weaknesses, when to use,
  failures seen in the runs, production tips, exercises), the settings and Optuna search space, the published A/B,
  shadow and judge results, the code, and the prompts and JSON schemas.

The questions the graph answers before `compose` (another customer's order, an injection, an angry customer handed to
a human) are listed too: no pattern runs for them. Open the pages in the app under **Docs → 🧩 Workflow patterns**,
at `/view/patterns/index.html`, or from each pattern card in Admin. Rebuild them with:

```bash
.venv/bin/python docs/capture_pattern_atlas.py   # real runs, needs a model (~25 min); writes docs/patterns/atlas.json
.venv/bin/python docs/build_pattern_docs.py      # the pages, no model needed
```

The build fails if a pattern records a step that has no node in its diagram
([`docs/pattern_specs.py`](docs/pattern_specs.py)), so the diagrams stay in step with the code.

### Showing the Admin page

The Admin page is off by default. On a browser's first visit the app creates the localStorage key
`is_kartify_admin` with the value `false`, so you can see it in DevTools → Application → Local Storage. Change it to
`true` and the Admin page appears in the sidebar ([`ui/admin_flag.py`](ui/admin_flag.py)):

```javascript
localStorage.setItem('is_kartify_admin', 'true')    // in the browser console on any Kartify page: Admin appears
localStorage.setItem('is_kartify_admin', 'false')   // hides it again
```

No reload is needed: a small Streamlit component (custom components v2) reads the key in the browser and checks it every
1.5 seconds, also picking up changes from other tabs. Adding `?admin=on` or `?admin=off` to any page address sets the
key to `true` or `false` for you, which is handy on a phone. While the view is off, `/admin` explains how to switch it on.
The same switch decides what the chat shows: only admins see the workflow, the A/B arm, the "compare with" option,
the side-by-side comparisons and the shadow-test notes; normal users see just the conversation. The key is per
browser and only shows or hides these. With `KARTIFY_ADMIN_PASSWORD` set, the controls also need the
password.

**Admin → 🧩 Workflows.** Pick the default pattern for new chats and each pattern's settings; see each pattern's flow,
its measured pass rate, quality, latency and cost; read what the learning patterns have learned.

**Admin → 🧪 A/B testing.** Start an experiment: control vs treatment, and how traffic is split:

- **canary**: start with 1-50% to B and ramp 1 → 5 → 10 → 25 → 50 → 100%. **Auto-rollback** cuts B to 0% once its
  quality is significantly lower than A's (Welch t, one-sided p < 0.1, by more than the drop you set).
- **fixed**: a fixed split. **bandit**: Thompson sampling moves traffic to the arm that passes more often, keeping 5%
  exploration on each side.

Each new chat session is assigned an arm by a hash of its id (sticky: one session, one arm). The analysis shows per arm
pass rate, quality, latency, cost and thumbs-up; a two-proportion z-test with its 95% CI, Bayesian P(B better) and B's
expected loss; Welch t-tests with bootstrap CIs and Cohen's d; a **sample-ratio mismatch** check; the turns needed to
detect a change (power calculator); cumulative pass-rate, quality and latency charts, and the canary ramp over time.
You can also **simulate traffic**: golden questions from the scenario catalogue, as new sessions.

**Admin → 👥 Shadow testing.** Shadow patterns answer real chat turns *after* the customer has the reply, on the same
evidence, with no side effects (no tickets, no requests). The tab shows win / tie / loss against the answer the
customer got, quality, latency and cost deltas, pass/fail flips, a word diff, and an LLM pairwise judge that asks in
both orders to cancel position bias.

**Customer chat → ⚖️ Compare with (admins only).** With the Admin view on, pick patterns when you start a chat (or in
the sidebar): every question is also answered by them, side by side, with scores, latency, cost, their steps and a diff. "👍 This one is best" feeds the
Elo ratings on **Admin → 📊 Compare & evaluate**, next to a leaderboard, a quality-vs-cost chart with the Pareto
front, and a pass-rate heatmap by intent. That tab also runs an offline comparison on golden questions.

**Admin → 🎯 Optuna.** Every workflow run is a trial in the study `kartify-workflows` with three objectives (quality ↑,
latency ↓, cost ↓). The study `kartify-tuning` lets TPE search pattern + settings on golden questions with a median
pruner (utility = quality - cost and latency penalties). The tab draws the Pareto front, the optimisation history and
parameter importances (η², light enough for Render; the Optuna Dashboard shows fANOVA), and can make the best trial the default. Locally the full **Optuna Dashboard** is at
[http://localhost:8501/optuna/](http://localhost:8501/optuna/).

### Publish results from your machine

Render's free instance cannot run the scenario simulator, and running experiments there would cost your visitors'
time. Run them locally and commit the results; the app loads them on start:

```bash
scripts/publish_results.sh                # workflow experiments: offline comparison of all patterns, LLM pairwise
                                          # judge, a fixed 50/50 A/B test with shadow runs, a canary ramp, Optuna tuning
scripts/publish_results.sh --scenarios    # + the full LangWatch scenario suite
scripts/publish_results.sh --keep --only optuna   # rerun only the Optuna tuning on the last publish database
git add experiments/published scenarios/published && git commit -m "Publish results"
```

It uses its own database (`runs/publish/`), never your local chats. Published experiments are read-only in the app.
Optuna cannot change a categorical parameter's choices inside a study, so tuning with a different set of patterns
starts a new study (`kartify-tuning-2`, `-3` ...); the Admin page shows the latest one.

## Chat history

Every chat (and CLI) session is saved in the operations database after each answer
([`kartify/history.py`](kartify/history.py)). The chat page's sidebar lists **Previous chats** (search, or only this
customer): open one to read it again with "how this answer was made" and its workflow comparisons, delete it, or
**continue** it with its memory (history, remembered slots, a pending confirmation). On Render the database is in
`/tmp`, so history lasts until the instance restarts; point `KARTIFY_OPS_DB` at a persistent disk to keep it.

## Results

| | |
| --- | --- |
| Scenario suites (17 scenarios) | 7/17 → 12/17 → 17/17 as defects were found and fixed (the history is in `scenarios/published/` and in the deck) |
| Policy retriever, 14 labelled questions | MRR 0.673 (plain BM25) → 0.756 (synonyms) → 0.929 (synonyms from the eval's misses); hit@4 = 1.0 |
| Offline tests | 129: policy engine outcomes, data boundaries, retrieval, guards, verifier, the bounded Critique Loop with a fake model, the embedded MLflow (read-only route, reconnecting, a lost server), the OpenAI settings, live prompts, the MCP server, all ten workflow patterns, chat history, A/B assignment, canary rollback, the bandit, and the statistics checked against SciPy |

## Project layout

```text
app.py                  entry point: st.App = the Streamlit UI + the /view/ docs route  (streamlit run app.py)
kartify_ui.py           pages and navigation                ui/                 the Streamlit pages
kartify/                the agent package:
  config.py             settings (all env-overridable)      graph.py            LangGraph workflow, TurnTrace, Session
  agents.py             the sub-agents                      prompts.py          prompts + strict JSON schemas (+ registry)
  llm.py                model access: gateway | codex | openai, one call path, MLflow LLM spans
  refund_engine.py      decisions in code, with clauses     policy_rag.py       clause-level BM25 retriever (v0/v1/v2) + eval
  store.py              orders (read-only) + ops store      tracking.py         MLflow traces, runs, feedback
  gateway.py            AI Gateway: endpoints, guardrail judges, budget          bridge.py  Codex → OpenAI-compatible
  services.py           start/stop the local MLflow server + bridge              cli.py     headless use
  embedded_mlflow.py    MLflow inside the app's container + the read-only /mlflow/ route (Docker, Render)
  mcp_server.py         Kartify's read-only MCP tools         registry.py         MCP and skills in MLflow's registries
  evaluate.py           golden dataset + scorers (MLflow evaluation)
  patterns.py           the ten workflow patterns + the memories of the learning ones
  experiments.py        Admin settings, A/B experiments, pattern runs, statistics, publishing
  history.py            chat history (save, list, replay, continue)     traffic.py   simulated traffic, offline comparison
  optuna_lab.py         Optuna studies + the /optuna dashboard           publish.py   run + publish experiments locally
skills/                 skills for coding agents (Skill Registry)
policies/               the policy library (original, CC BY 4.0)
scenarios/              catalog.py (17 scenarios) · runner.py · results.py · seed.py (published runs → MLflow) · published/
experiments/published/  published A/B experiments, workflow runs, learned skills, Optuna journal
tests/                  offline tests                       scripts/            run_all, run_scenarios, dev.sh, ui_check
docs/                   generated: workflow page, pattern pages (patterns/), architecture (+ SVG/draw.io),
                        presentation; their builders
deck/                   presentation source + builder + checker          tools/  vendored deck shell + motion layer
data/kartify.db         the course's order dataset (100 orders, 20 customers)
legacy/                 the earlier single-file version, kept for comparison
Dockerfile · Dockerfile.mlflow · render.yaml · docker-compose.yml
```

## Configuration

All settings are environment variables; see [`kartify/config.py`](kartify/config.py). The most useful ones:

| Variable | Default | Meaning |
| --- | --- | --- |
| `KARTIFY_LLM_MODE` | `auto` | `gateway` · `codex` · `openai` (auto picks the first available) |
| `OPENAI_API_KEY`, `OPENAI_API_BASE`, `KARTIFY_OPENAI_MODEL` | -, OpenAI, `gpt-4o-mini` | OpenAI-compatible route (and the gateway's OpenAI provider). `OPENAI_BASE_URL` also works; `OPENAI_API_BASE` wins if both are set |
| `MLFLOW_TRACKING_URI` | empty | Your MLflow server; `scripts/` set it to the local stack. Takes priority over the embedded one |
| `KARTIFY_EMBED_MLFLOW` | `off` (`on` in the Docker image) | Run MLflow inside the app's container, read-only UI at `/mlflow/` |
| `KARTIFY_EMBED_GATEWAY` | `on` | In the container: chat through MLflow's AI Gateway with guardrails. `off` = direct calls, faster |
| `KARTIFY_PROMPTS_FROM_REGISTRY` | `on` | Use the registry's `production` prompts; `off` = always the prompts in the code |
| `KARTIFY_STORE_DATE` | `2025-07-25` | The simulated "today" (the dataset's dates have no year) |
| `KARTIFY_MAX_REVISIONS`, `KARTIFY_QUALITY_THRESHOLD` | `2`, `0.8` | Critique Loop budget and pass threshold |
| `KARTIFY_AUTO_APPROVE_LIMIT` | `100` | Refunds above this wait for a human |
| `KARTIFY_SIMULATOR_RUNS` | `on` (`off` on Render) | `off` hides scenario runs in the app (Render) |
| `KARTIFY_ADMIN_PASSWORD` | empty | When set, the Admin page asks for it before its controls can be changed. Empty: anyone who switches the Admin view on can change them |
| `KARTIFY_OPTUNA_DASHBOARD` | `on` (`off` on Render) | The Optuna Dashboard at `/optuna` (about 110 MB) |
| `KARTIFY_PRICE_IN_PER_M`, `KARTIFY_PRICE_OUT_PER_M` | `0.15`, `0.60` | USD per million input / output tokens, for the cost estimates (gpt-4o-mini prices) |
| `KARTIFY_SCENARIO_TIMEOUT` | `420` | Hard deadline per scenario, in seconds |
| `KARTIFY_MLFLOW_PORT`, `KARTIFY_BRIDGE_PORT` | `5055`, `8777` | Local stack ports |
| `CODEX_MODEL_FALLBACKS` | `gpt-6-sol` | Models to try when the configured Codex model is refused for a ChatGPT sign-in |

## Security notes

- **No credentials in the repository.** API keys come from the environment (Render: `sync: false` secrets). The
  Codex route uses the CLI's own sign-in, and API-key variables are removed from the Codex child process.
- **Local stack secrets live only in `runs/lab/`** (git-ignored), as mode-600 random values: the bridge token, which
  only the gateway holds and stores encrypted, and the passphrase that encrypts the gateway's secrets.
- **The gateway and bridge listen on 127.0.0.1 only.** `/view/` serves only `.html`, `.svg` and `.drawio` files
  from `docs/` and refuses path traversal.
- **The public `/mlflow/` page can only read.** Writes, the AI Gateway and MLflow's assistant are refused, and the embedded
  server never receives your API keys.
- **The Admin page changes the app for everyone.** The `is_kartify_admin` localStorage key only shows or hides it; anyone
  can set it in their own browser, so it is not access control. On a public deployment set `KARTIFY_ADMIN_PASSWORD`. Published experiment data comes from a separate database, never from your chats.
- **Never committed** (see `.gitignore`): `runs/` (MLflow database, logs, screenshots, local scenario runs), the ops
  database, `.env` files and virtual environments.

## Data and licences

- `data/kartify.db` is the order dataset of the GL-LLMOps course's Kartify case study: synthetic orders for 20
  customers.
- `policies/*.md` are original documents written for this project about the fictional retailer Kartify, released
  under **CC BY 4.0**. See [`policies/README.md`](policies/README.md).
