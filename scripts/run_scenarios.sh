#!/usr/bin/env bash
# Run the LangWatch scenarios on their own - any time after scripts/run_all.sh (or as part of
# scripts/run_all_with_scenarios.sh). Progress is shown live, one line per scenario.
#
#   scripts/run_scenarios.sh                        all 17 scenarios (~6 min), then rebuild docs + deck with the results
#   scripts/run_scenarios.sh --quick                3 scenarios (~1 min)
#   scripts/run_scenarios.sh lost-parcel kettle-opened-fee      only these (ids: scenarios/catalog.py)
#   options: --concurrency 3   --no-docs (don't rebuild the docs/deck)   --timeout 420 (seconds per scenario)
#
# Needs model access (the Codex CLI signed in, or OPENAI_API_KEY). The MLflow stack is started if it is not running.
# Log: runs/run_all/scenarios.log · results: runs/scenarios/<suite>.json (+ scenarios/published/ for full suites).
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
PY="$ROOT/.venv/bin/python"
export MLFLOW_DISABLE_AGENT_HINT=1 PYTHONPATH="$ROOT"
B=$'\e[1m'; G=$'\e[32m'; R=$'\e[31m'; Y=$'\e[33m'; D=$'\e[2m'; N=$'\e[0m'

QUICK=0 DOCS=1 CONC=3 IDS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --quick) QUICK=1 ;; --no-docs) DOCS=0 ;; --concurrency) CONC=$2; shift ;;
    --timeout) export KARTIFY_SCENARIO_TIMEOUT=$2; shift ;;
    -h|--help) awk 'NR>1 && /^#/ {sub(/^# ?/, ""); print; next} NR>1 {exit}' "$0"; exit 0 ;;
    -*) echo "unknown option $1 (see --help)"; exit 2 ;;
    *) IDS+=("$1") ;;
  esac; shift
done
[ $QUICK = 1 ] && [ ${#IDS[@]} -eq 0 ] && IDS=(status-delivered return-sealed-confirm injection-gateway)

[ -x "$PY" ] || { echo "${R}No .venv - run scripts/run_all.sh first (it sets everything up).${N}"; exit 1; }

# model access + stack (idempotent: reuses a running MLflow / bridge)
if "$PY" -c "from kartify import codex_cli as c; import sys; sys.exit(0 if c.status()['ok'] else 1)" 2>/dev/null; then
  PROVIDER=codex
elif [ -n "${OPENAI_API_KEY:-}" ]; then
  PROVIDER=openai
else
  echo "${R}Scenarios need a model: sign in to the Codex CLI (codex login) or set OPENAI_API_KEY.${N}"; exit 1
fi
export MLFLOW_TRACKING_URI=${MLFLOW_TRACKING_URI:-http://127.0.0.1:${KARTIFY_MLFLOW_PORT:-5055}}
mkdir -p runs/run_all
printf "%s▶ Stack (%s)%s " "$B" "$PROVIDER" "$N"
if KARTIFY_GATEWAY_PROVIDER=$PROVIDER "$PY" -m kartify.services up > runs/run_all/scenarios-stack.log 2>&1; then
  echo "${G}✅ ready${N} ${D}$MLFLOW_TRACKING_URI${N}"
else
  echo "${R}❌ see runs/run_all/scenarios-stack.log${N}"; tail -15 runs/run_all/scenarios-stack.log; exit 1
fi

N_SC=${#IDS[@]}; [ $N_SC -eq 0 ] && N_SC=17
echo "${B}▶ LangWatch scenarios${N} ($N_SC, $CONC in parallel, ≤${KARTIFY_SCENARIO_TIMEOUT:-420}s each) - live:"
t0=$SECONDS
# full output to the log; started / verdict / failure lines live on the console
"$PY" -u -m scenarios.runner ${IDS[@]+"${IDS[@]}"} --concurrency "$CONC" 2>&1 | tee runs/run_all/scenarios.log \
  | grep --line-buffered -E "^(▶|✅|❌|      ✗)|passed \(" | sed -u -e "s/^▶/  ${D}▶/" -e "s/started$/started${N}/" -e 's/^/  /'
RC=${PIPESTATUS[0]}
echo "  ${D}($((SECONDS - t0))s · full log runs/run_all/scenarios.log)${N}"

SUITE=$(ls -t runs/scenarios/*.json 2>/dev/null | head -1)
if [ -n "$SUITE" ] && [ ${#IDS[@]} -eq 0 ]; then         # a full suite: publish it for Render's history + the docs
  "$PY" -c "from scenarios.results import publish; print('  published', publish('$SUITE').name)"
fi
if [ $DOCS = 1 ]; then
  KIT="$ROOT/tools/living-ui.js"
  if [ -f "$KIT" ]; then
    "$PY" docs/build_workflow_doc.py > runs/run_all/scenarios-docs.log 2>&1 && echo "  ${G}✅${N} LangGraph workflow docs rebuilt (replays)"
    [ -f "$ROOT/tools/deckshell.py" ] && "$PY" deck/build_deck.py >> runs/run_all/scenarios-docs.log 2>&1 \
      && echo "  ${G}✅${N} presentation rebuilt (suite numbers)"
  else
    echo "  ${Y}⏭${N}  docs not rebuilt (interactive-web-motion skill not found)"
  fi
fi
[ $RC -eq 0 ] && echo "${G}All scenarios passed.${N}" || echo "${R}Some scenarios failed - see the ✗ lines above.${N}"
exit $RC
