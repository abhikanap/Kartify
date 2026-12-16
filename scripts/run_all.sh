#!/usr/bin/env bash
# Kartify Support - everything, end to end, with one command.
#
#   scripts/run_all.sh                    setup → stack → tests → eval → docs → checks → app → browser   (~3 min)
#   scripts/run_all.sh --with-scenarios   + all 17 LangWatch scenarios before the docs (~6 min more; live progress)
#   scripts/run_all.sh --with-scenarios --quick     + 3 scenarios only (~1 min more)
#   Scenarios later, on their own:         scripts/run_scenarios.sh [--quick]
#   Everything incl. scenarios:            scripts/run_all_with_scenarios.sh [options]
#   scripts/run_all.sh --no-app           stop after the checks (CI style); the stack keeps running
#   scripts/run_all.sh --docker           also build the Render image and smoke-test it under 512 MB
#   scripts/run_all.sh --down             stop the stack and the app, then exit
#   options: --no-docs  --no-checks  --port 8501
#            --open-all     open the app, the docs (/view/) and MLflow in the browser when everything is ready
#            --no-browser   don't open the browser (it opens the app by default; never in CI or without a terminal)
#
# Model access is chosen automatically:
#   Codex CLI signed in with ChatGPT   → MLflow + Codex bridge + AI Gateway (endpoints, guardrails, budget)  [full]
#   else OPENAI_API_KEY is set         → MLflow + AI Gateway with the OpenAI provider                          [full]
#   else                               → offline: tests, docs and the app (chat needs a model, so it says so)
# Every step is timed; the summary is printed at the end and saved to runs/run_all_summary.txt.
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)

QUICK=0 SCEN=0 DOCS=1 CHECKS=1 APP=1 DOCKER=0 DOWN=0 BROWSER=1 OPEN_ALL=0 PORT=${PORT:-8501}
while [ $# -gt 0 ]; do
  case "$1" in
    --quick) QUICK=1 ;; --with-scenarios) SCEN=1 ;; --no-scenarios) SCEN=0 ;; --no-docs) DOCS=0 ;; --no-checks) CHECKS=0 ;;
    --no-app) APP=0 ;; --docker) DOCKER=1 ;; --down) DOWN=1 ;; --port) PORT=$2; shift ;;
    --no-browser) BROWSER=0 ;; --open-all) OPEN_ALL=1 ;;
    -h|--help) awk 'NR>1 && /^#/ {sub(/^# ?/, ""); print; next} NR>1 {exit}' "$0"; exit 0 ;;
    *) echo "unknown option $1 (see --help)"; exit 2 ;;
  esac; shift
done

PY="$ROOT/.venv/bin/python"
export MLFLOW_DISABLE_AGENT_HINT=1 PYTHONPATH="$ROOT"
MLFLOW_PORT=${KARTIFY_MLFLOW_PORT:-5055}
LOGS="$ROOT/runs/run_all"; mkdir -p "$LOGS"
SUMMARY="$ROOT/runs/run_all_summary.txt"; : > "$SUMMARY"
B=$'\e[1m'; G=$'\e[32m'; Y=$'\e[33m'; R=$'\e[31m'; D=$'\e[2m'; N=$'\e[0m'

note() { printf "%s\n" "$*" | tee -a "$SUMMARY"; }
# step "<name>" <command...> : runs the command, logs to runs/run_all/<n>.log, records ✅/❌ and seconds.
STEPN=0 FAILED=0
step() {
  local name=$1; shift; STEPN=$((STEPN + 1))
  local log="$LOGS/$(printf %02d $STEPN)-$(echo "$name" | tr ' /' '__' | tr -cd '[:alnum:]_-').log"
  printf "%s▶ %-50s%s" "$B" "$name" "$N"
  local t0=$SECONDS
  if "$@" > "$log" 2>&1; then
    printf "%s✅ %4ss%s  %s%s%s\n" "$G" $((SECONDS - t0)) "$N" "$D" "$(tail -1 "$log" | cut -c1-90)" "$N"
    echo "✅ $name ($((SECONDS - t0))s)" >> "$SUMMARY"
  else
    printf "%s❌ %4ss%s  see %s\n" "$R" $((SECONDS - t0)) "$N" "${log#$ROOT/}"
    echo "❌ $name ($((SECONDS - t0))s) - ${log#$ROOT/}" >> "$SUMMARY"; tail -15 "$log" | sed 's/^/     /'
    FAILED=$((FAILED + 1)); return 1
  fi
}
skip() { printf "%s⏭  %-50s%s %s\n" "$Y" "$1" "$N" "$2"; echo "⏭  $1 - $2" >> "$SUMMARY"; }

stop_app() { [ -f runs/app.pid ] && kill "$(cat runs/app.pid)" 2>/dev/null; rm -f runs/app.pid; }

# open_url <url>: the platform's opener (override with KARTIFY_BROWSER_CMD, e.g. "echo" to test without a browser)
open_url() {
  local url=$1
  if [ -n "${KARTIFY_BROWSER_CMD:-}" ]; then $KARTIFY_BROWSER_CMD "$url"; return; fi
  case "$(uname -s)" in
    Darwin) open "$url" ;;
    Linux)  if grep -qi microsoft /proc/version 2>/dev/null; then (command -v wslview >/dev/null && wslview "$url") || cmd.exe /c start "" "$url" 2>/dev/null
            else xdg-open "$url" >/dev/null 2>&1 & fi ;;
    MINGW*|MSYS*|CYGWIN*) start "" "$url" ;;
    *) return 1 ;;
  esac
}
want_browser() {   # only when the app keeps running, a person is watching, and nobody said no
  [ $APP = 1 ] && [ $BROWSER = 1 ] && [ -z "${CI:-}" ] && [ -z "${KARTIFY_NO_BROWSER:-}" ] && { [ -t 1 ] || [ -n "${KARTIFY_BROWSER_CMD:-}" ]; }
}

if [ $DOWN = 1 ]; then
  stop_app; [ -x "$PY" ] && "$PY" -m kartify.services down; exit 0
fi

echo "${B}🛒 Kartify Support · end-to-end run${N}  $(date '+%Y-%m-%d %H:%M')  ${D}(logs: runs/run_all/)${N}"

# ── 1 · environment ───────────────────────────────────────────────────────────────────────────────────────────
setup_env() {
  if command -v uv >/dev/null; then
    [ -x "$PY" ] || uv venv --python 3.12 .venv
    uv pip install --python "$PY" -q -r requirements-dev.txt
  else
    [ -x "$PY" ] || python3 -m venv .venv
    "$PY" -m pip install -q -r requirements-dev.txt
  fi
  "$PY" -c "import streamlit, langgraph, mlflow, scenario; print('python', __import__('sys').version.split()[0], '· streamlit', streamlit.__version__, '· mlflow', mlflow.__version__)"
}
step "Python env + packages (.venv, py3.12)" setup_env || { echo "Cannot continue without the environment."; exit 1; }

# ── 2 · model access + local stack ────────────────────────────────────────────────────────────────────────────
ROUTE=offline
if "$PY" -c "from kartify import codex_cli as c; import sys; sys.exit(0 if c.status()['ok'] else 1)" 2>/dev/null; then
  ROUTE=codex
elif [ -n "${OPENAI_API_KEY:-}" ]; then
  ROUTE=openai
fi
note "Model route: $ROUTE"
if [ $ROUTE != offline ]; then
  export MLFLOW_TRACKING_URI=${MLFLOW_TRACKING_URI:-http://127.0.0.1:$MLFLOW_PORT}
  if [ $ROUTE = codex ]; then
    step "Stack: MLflow + Codex bridge + AI Gateway" "$PY" -m kartify.services up || exit 1
  else
    step "Stack: MLflow + AI Gateway (OpenAI provider)" env KARTIFY_GATEWAY_PROVIDER=openai "$PY" -m kartify.services up || exit 1
  fi
  step "Model check (gateway mode resolved)" "$PY" -c "from kartify import llm; d = llm.describe(); print('mode', d['mode'], '· guardrails', d['guardrails'])"
else
  skip "Stack" "no Codex sign-in and no OPENAI_API_KEY → offline (tests, docs, UI only)"
fi

# ── 3 · tests + evals ─────────────────────────────────────────────────────────────────────────────────────────
step "Offline tests (engine, retriever, guards, loop)" "$PY" -m pytest tests -q
step "Retrieval eval v0, v1, v2 (logged to MLflow)" "$PY" -m kartify.cli retrieval-eval

# ── 4 · scenarios (opt-in: --with-scenarios; or later with scripts/run_scenarios.sh) ─────────────────────────────
if [ $SCEN = 1 ] && [ $ROUTE != offline ]; then
  STEPN=$((STEPN + 1)); t0=$SECONDS
  echo "${B}▶ LangWatch scenarios$([ $QUICK = 1 ] && echo ' (quick: 3)' || echo ' (all 17)') - live progress:${N}"
  if scripts/run_scenarios.sh --no-docs $([ $QUICK = 1 ] && echo --quick); then
    echo "✅ LangWatch scenarios ($((SECONDS - t0))s)" >> "$SUMMARY"
  else
    echo "❌ LangWatch scenarios ($((SECONDS - t0))s) - runs/run_all/scenarios.log" >> "$SUMMARY"; FAILED=$((FAILED + 1))
  fi
elif [ $SCEN = 1 ]; then
  skip "LangWatch scenarios" "need a model (Codex sign-in or OPENAI_API_KEY)"
else
  skip "LangWatch scenarios" "not in this run - scripts/run_scenarios.sh (later) or scripts/run_all_with_scenarios.sh"
fi

# ── 5 · docs ──────────────────────────────────────────────────────────────────────────────────────────────────
ARCH=${ARCH_SKILL:-$HOME/.claude/skills/marvellous-aws-architecture-docs/scripts/build_arch.py}
KIT="$ROOT/tools/living-ui.js"
SHELLPY="$ROOT/tools/deckshell.py"
if [ $DOCS = 1 ]; then
  if [ -f "$ARCH" ]; then
    step "Architecture diagrams (docs/architecture)" "$PY" "$ARCH" docs/arch_specs.py --out docs/architecture --title "Kartify Support - architecture" \
      --intro "Kartify Support: a multi-agent order assistant with decisions in code, an MLflow AI Gateway with guardrails, MLflow tracing and LangWatch scenario tests. Stages follow the course's 8-stage Agentic AI lifecycle."
  else skip "Architecture diagrams" "architecture skill not found - keeping the committed docs/architecture"; fi
  if [ -f "$KIT" ]; then
    step "LangGraph workflow docs (verified vs graph)" "$PY" docs/build_workflow_doc.py
  else skip "LangGraph workflow docs" "interactive-web-motion skill not found - keeping the committed page"; fi
  if [ -f "$KIT" ] && [ -f "$SHELLPY" ]; then
    step "Presentation (real run numbers)" "$PY" deck/build_deck.py
  else skip "Presentation" "deck shell not found - keeping the committed deck"; fi
else
  skip "Docs" "skipped (--no-docs)"
fi

# ── 6 · checks in a real browser ──────────────────────────────────────────────────────────────────────────────
start_app() {
  stop_app
  nohup "$PY" -m streamlit run app.py --server.port "$PORT" --server.headless true > runs/app.log 2>&1 &
  echo $! > runs/app.pid
  for _ in $(seq 1 90); do curl -sf "http://127.0.0.1:$PORT/_stcore/health" >/dev/null && return 0; sleep 1; done
  tail -20 runs/app.log; return 1
}
step "App: streamlit run app.py (:$PORT)" start_app || exit 1
step "Docs served as pages (/view/)" bash -c "curl -sf -o /dev/null http://127.0.0.1:$PORT/view/langgraph_workflow.html && curl -sf -o /dev/null http://127.0.0.1:$PORT/view/architecture/index.html && curl -sf -o /dev/null http://127.0.0.1:$PORT/view/Kartify_Agentic_Lifecycle_Presentation.html && echo '3 docs render at /view/'"
if [ $CHECKS = 1 ]; then
  if "$PY" -c "import playwright" 2>/dev/null && { [ -d "/Applications/Google Chrome.app" ] || command -v google-chrome >/dev/null; }; then
    if [ $ROUTE != offline ]; then
      step "Browser check: 8 pages + a chat turn" "$PY" scripts/ui_check.py "http://127.0.0.1:$PORT" --chat --out runs/ui
    else
      step "Browser check: 8 pages" "$PY" scripts/ui_check.py "http://127.0.0.1:$PORT" --out runs/ui
    fi
    step "Deck check: every slide, desktop + phone" "$PY" deck/check_deck.py
  else skip "Browser checks" "needs playwright + Google Chrome"; fi
else
  skip "Browser checks" "skipped (--no-checks)"
fi

# ── 7 · optional: the Render image ────────────────────────────────────────────────────────────────────────────
if [ $DOCKER = 1 ]; then
  docker_smoke() {
    docker build -q -t kartify-support:local . >/dev/null || return 1
    docker rm -f kartify-smoke >/dev/null 2>&1
    docker run -d --name kartify-smoke -e PORT=10000 -e RENDER=true -e KARTIFY_EMBED_MLFLOW_DELAY=1 -e OPENAI_API_KEY=sk-smoke-test -p 10099:10000 --memory 512m kartify-support:local >/dev/null || return 1
    for _ in $(seq 1 60); do curl -sf http://127.0.0.1:10099/_stcore/health >/dev/null && break; sleep 2; done
    curl -sf -o /dev/null http://127.0.0.1:10099/view/langgraph_workflow.html || { docker logs kartify-smoke | tail; docker rm -f kartify-smoke; return 1; }
    for _ in $(seq 1 60); do curl -sf http://127.0.0.1:10099/mlflow/health >/dev/null && break; sleep 2; done
    curl -sf "http://127.0.0.1:10099/mlflow/ajax-api/2.0/mlflow/experiments/get?experiment_id=0" >/dev/null || { echo "MLflow did not start"; docker exec kartify-smoke sh -c 'tail -20 /tmp/kartify-runs/embedded-mlflow/server.log'; docker rm -f kartify-smoke; return 1; }
    [ "$(curl -s -o /dev/null -w '%{http_code}' -X POST -d '{}' http://127.0.0.1:10099/mlflow/ajax-api/2.0/mlflow/experiments/create)" = 403 ] || { echo "/mlflow/ accepted a write"; docker rm -f kartify-smoke; return 1; }
    for _ in $(seq 1 45); do curl -s http://127.0.0.1:10099/mlflow/ajax-api/3.0/mlflow/gateway/guardrails/list | grep -q kartify-output-safety && break; sleep 2; done
    curl -s http://127.0.0.1:10099/mlflow/ajax-api/3.0/mlflow/gateway/guardrails/list | grep -q kartify-output-safety || { echo "AI Gateway was not configured"; docker logs kartify-smoke 2>&1 | tail; docker rm -f kartify-smoke; return 1; }
    [ "$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:10099/mlflow/ajax-api/3.0/mlflow/gateway/secrets/list)" = 403 ] || { echo "/mlflow/ showed gateway secrets"; docker rm -f kartify-smoke; return 1; }
    curl -s -X POST -d '{"jsonrpc":"2.0","id":1,"method":"tools/list"}' http://127.0.0.1:10099/mcp | grep -q check_eligibility || { echo "/mcp did not answer"; docker rm -f kartify-smoke; return 1; }
    echo "container healthy, /view/ ok, /mlflow/ ok (read-only), AI Gateway + guardrails ok, /mcp ok, memory $(docker exec kartify-smoke sh -c 'grep -E "^anon " /sys/fs/cgroup/memory.stat' | awk '{printf "%d MB", $2/1048576}')"
    docker rm -f kartify-smoke >/dev/null
  }
  step "Docker image (Render) smoke test, 512 MB" docker_smoke
fi

# ── summary ───────────────────────────────────────────────────────────────────────────────────────────────────
echo
note "──────────────────────────────────────────────────────────────"
LAST=$(ls -t runs/scenarios/*.json 2>/dev/null | head -1)
[ -n "$LAST" ] && note "Last scenario suite: $("$PY" -c "import json,sys; s=json.load(open(sys.argv[1])); print(f\"{s['passed']}/{s['n']} passed ({s['suite_id']})\")" "$LAST")"
note "App          http://localhost:$PORT"
note "Docs         http://localhost:$PORT/view/   (workflow · architecture · presentation)"
[ $ROUTE != offline ] && note "MLflow       $MLFLOW_TRACKING_URI   (kartify-support · kartify-gateway · kartify-scenarios · AI Gateway · Prompts)"
note "Stop         scripts/run_all.sh --down"
if [ $FAILED -gt 0 ]; then echo "${R}$FAILED step(s) failed - see runs/run_all/${N}"; echo "$FAILED step(s) failed - see runs/run_all/" >> "$SUMMARY"
else echo "${G}All steps passed.${N}"; echo "All steps passed." >> "$SUMMARY"; fi

if [ $APP = 1 ]; then
  if want_browser; then
    echo "${B}🌐 Opening the app in your browser…${N}"
    open_url "http://localhost:$PORT" || echo "   (could not open a browser - visit http://localhost:$PORT)"
    if [ $OPEN_ALL = 1 ]; then
      open_url "http://localhost:$PORT/view/"
      [ $ROUTE != offline ] && open_url "$MLFLOW_TRACKING_URI"
    fi
  fi
  echo "${B}The app is running - press Ctrl+C to stop it (the MLflow stack keeps running; --down stops it).${N}"
  trap 'stop_app; echo; exit 0' INT TERM
  tail -n 0 -f runs/app.log
else
  stop_app
fi
exit $([ $FAILED -eq 0 ] && echo 0 || echo 1)
