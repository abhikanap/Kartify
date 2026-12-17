#!/usr/bin/env bash
# Run the workflow experiments (and optionally the LangWatch scenarios) on YOUR machine and publish the results into the
# repo, so a deployment that cannot run them (Render free: 512 MB) still shows real data: the Admin page's A/B, shadow,
# comparison and Optuna views, and the Scenario simulator's Results history with working MLflow links.
#
#   scripts/publish_results.sh                     workflow experiments (~10-20 min with gpt-4o-mini)
#   scripts/publish_results.sh --scenarios         + the full LangWatch suite (scripts/run_scenarios.sh, ~6 min)
#   scripts/publish_results.sh --cases 4 --ab 20 --trials 6      a smaller run
#   options are passed to `python -m kartify.publish` (see --help there), except --scenarios
#
# Needs model access (the Codex CLI signed in, or OPENAI_API_KEY [+ OPENAI_API_BASE]). Writes:
#   experiments/published/experiments.json   A/B experiments, workflow runs, preferences, learned skills/SOPs/lessons
#   experiments/published/optuna.journal     the Optuna studies (kartify-workflows, kartify-tuning)
#   scenarios/published/<suite>.json         with --scenarios
# Then commit those files: the app loads them on start (kartify/experiments.py, scenarios/seed.py).
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
PY="$ROOT/.venv/bin/python"
export MLFLOW_DISABLE_AGENT_HINT=1 PYTHONPATH="$ROOT"
[ -x "$PY" ] || { echo "No .venv - run scripts/run_all.sh first (it sets everything up)."; exit 1; }

SCEN=0 ARGS=()
for a in "$@"; do
  case "$a" in
    --scenarios) SCEN=1 ;;
    -h|--help) awk 'NR>1 && /^#/ {sub(/^# ?/, ""); print; next} NR>1 {exit}' "$0"; "$PY" -m kartify.publish --help; exit 0 ;;
    *) ARGS+=("$a") ;;
  esac
done

if [ $SCEN = 1 ]; then
  echo "▶ LangWatch scenarios (published to scenarios/published/)"
  scripts/run_scenarios.sh --no-docs || echo "scenarios finished with failures (they are published as they are)"
fi
echo "▶ Workflow experiments (published to experiments/published/)"
MLFLOW_TRACKING_URI="" "$PY" -u -m kartify.publish ${ARGS[@]+"${ARGS[@]}"} 2>&1 | tee runs/publish.log
RC=${PIPESTATUS[0]}
[ $RC = 0 ] && echo "✅ Done. Review and commit: git add experiments/published scenarios/published" || echo "❌ see runs/publish.log"
exit $RC
