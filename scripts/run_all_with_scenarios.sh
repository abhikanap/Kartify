#!/usr/bin/env bash
# Everything end to end INCLUDING the 17 LangWatch scenarios (live progress), then docs, checks, app and browser.
#   scripts/run_all_with_scenarios.sh            ~9 min
#   scripts/run_all_with_scenarios.sh --quick    3 scenarios, ~4 min
# Takes every scripts/run_all.sh option (--no-app, --docker, --open-all, --no-browser, --port ...).
exec "$(dirname "$0")/run_all.sh" --with-scenarios "$@"
