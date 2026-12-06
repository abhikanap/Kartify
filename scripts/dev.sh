#!/usr/bin/env bash
# Local full stack for Kartify Support.
#   scripts/dev.sh up         MLflow server + Codex bridge + gateway endpoints/guardrails/prompts (idempotent)
#   scripts/dev.sh app        Streamlit app (app.py: UI + docs at /view/) in gateway mode with tracing
#   scripts/dev.sh scenarios  = scripts/run_scenarios.sh (live progress; e.g. --quick, or: lost-parcel --concurrency 2)
#   scripts/dev.sh all [opts] everything end to end (= scripts/run_all.sh: setup, stack, tests, scenarios, docs, checks, app)
#   scripts/dev.sh status | down
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
export MLFLOW_TRACKING_URI=${MLFLOW_TRACKING_URI:-http://127.0.0.1:${KARTIFY_MLFLOW_PORT:-5055}}
export MLFLOW_DISABLE_AGENT_HINT=1
cmd=${1:-status}; shift || true
case "$cmd" in
  up)        "$PY" -m kartify.services up ;;
  down)      "$PY" -m kartify.services down ;;
  status)    "$PY" -m kartify.services status; "$PY" -m kartify.cli status ;;
  app)       exec "$PY" -m streamlit run app.py --server.port "${PORT:-8501}" "$@" ;;
  scenarios) exec scripts/run_scenarios.sh "$@" ;;
  all)       exec scripts/run_all.sh "$@" ;;
  *) echo "usage: $0 up|app|scenarios|all|status|down"; exit 1 ;;
esac
