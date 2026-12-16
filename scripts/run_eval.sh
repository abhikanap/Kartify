#!/usr/bin/env bash
# MLflow evaluation of the agent on the golden dataset (kartify/evaluate.py). Starts the local stack if needed.
#   scripts/run_eval.sh [--limit 4]
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
[ -x "$PY" ] || { echo "No .venv - run scripts/run_all.sh first."; exit 1; }
export MLFLOW_TRACKING_URI=${MLFLOW_TRACKING_URI:-http://127.0.0.1:${KARTIFY_MLFLOW_PORT:-5055}} MLFLOW_DISABLE_AGENT_HINT=1
if [ -z "${KARTIFY_GATEWAY_PROVIDER:-}" ]; then
  KARTIFY_GATEWAY_PROVIDER=$("$PY" -c "from kartify import codex_cli, config as C
print('openai' if C.openai_key() and not codex_cli.status()['ok'] else 'codex')")
  export KARTIFY_GATEWAY_PROVIDER
fi
mkdir -p runs/run_all
"$PY" -m kartify.services up > runs/run_all/eval-stack.log 2>&1 || { tail -20 runs/run_all/eval-stack.log; exit 1; }
exec "$PY" -m kartify.evaluate "$@"
