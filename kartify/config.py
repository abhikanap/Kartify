"""All settings in one place. Every value can be overridden with an environment variable.

Three ways to reach a model (KARTIFY_LLM_MODE):

    gateway  the MLflow AI Gateway (endpoints, guardrails, budget, usage traces). Locally the gateway's
             provider is the Codex bridge (your ChatGPT subscription); on Render it is OpenAI.
    codex    the local Codex CLI directly, with no MLflow server needed.
    openai   any OpenAI-compatible API directly (OPENAI_API_KEY + optional OPENAI_API_BASE). Used on Render.

`auto` (the default) picks gateway when the MLflow server answers, codex when the CLI is installed, otherwise openai.
"""
from __future__ import annotations

import os
from datetime import date
from pathlib import Path


def _env(name: str, default: str) -> str:
    value = os.getenv(name)
    return value if value not in (None, "") else default


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(_env("KARTIFY_DATA_DIR", str(ROOT / "data")))
ORDERS_DB = Path(_env("KARTIFY_DB", str(DATA_DIR / "kartify.db")))          # read-only order data (course dataset)
OPS_DB = Path(_env("KARTIFY_OPS_DB", str(DATA_DIR / "kartify_ops.db")))     # writable: return requests, tickets
POLICY_DIR = Path(_env("KARTIFY_POLICY_DIR", str(ROOT / "policies")))
RUNS_DIR = Path(_env("KARTIFY_RUNS_DIR", str(ROOT / "runs")))                # logs, local traces, scenario results
LOG_LEVEL = _env("KARTIFY_LOG_LEVEL", "INFO").upper()

# The dataset's dates are "dd-mm" without a year (orders 1-15 July). The course deck uses "Today: 25 July",
# so the store runs on a simulated date. All date arithmetic is done in code, never by the model.
STORE_YEAR = int(_env("KARTIFY_STORE_YEAR", "2025"))
STORE_DATE = date.fromisoformat(_env("KARTIFY_STORE_DATE", f"{STORE_YEAR}-07-25"))

# ── Model access ──────────────────────────────────────────────────────────────────────────────────────────────
LLM_MODE = _env("KARTIFY_LLM_MODE", "auto")                  # auto | gateway | codex | openai
MLFLOW_TRACKING_URI = _env("MLFLOW_TRACKING_URI", "")         # empty = tracing off; app.py fills it in when MLflow is embedded
MLFLOW_PORT = int(_env("KARTIFY_MLFLOW_PORT", "5055"))
BRIDGE_PORT = int(_env("KARTIFY_BRIDGE_PORT", "8777"))
EXPERIMENT = _env("KARTIFY_EXPERIMENT", "kartify-support")
GATEWAY_EXPERIMENT = _env("KARTIFY_GATEWAY_EXPERIMENT", "kartify-gateway")
SCENARIO_EXPERIMENT = _env("KARTIFY_SCENARIO_EXPERIMENT", "kartify-scenarios")

# One gateway endpoint per ROLE, so each role can get its own model, guardrails and budget.
ENDPOINTS = {
    "router": _env("KARTIFY_EP_ROUTER", "kartify-router"),         # intake: BEFORE guardrail (prompt injection)
    "responder": _env("KARTIFY_EP_RESPONDER", "kartify-responder"),  # customer-facing text: AFTER guardrail (safety)
    "critic": _env("KARTIFY_EP_CRITIC", "kartify-critic"),           # critic, verifier, case summaries: no guardrails
    "judge": _env("KARTIFY_EP_JUDGE", "kartify-judge"),              # guardrail judges call this (never guarded itself)
    "simulator": _env("KARTIFY_EP_SIMULATOR", "kartify-simulator"),  # LangWatch user simulator + scenario judge
}

OPENAI_MODEL = _env("KARTIFY_OPENAI_MODEL", "gpt-4o-mini")       # openai mode and the gateway's OpenAI provider


def openai_key() -> str:
    """OPENAI_API_KEY without the spaces, quotes or line break that often come along when it is pasted into a dashboard."""
    return os.getenv("OPENAI_API_KEY", "").strip().strip("\"'").strip()


def openai_base() -> str:
    """OPENAI_API_BASE, or OPENAI_BASE_URL (the OpenAI SDK's name for the same thing), or OpenAI itself."""
    for name in ("OPENAI_API_BASE", "OPENAI_BASE_URL"):
        url = os.getenv(name, "").strip().strip("\"'").strip().rstrip("/")
        if url:
            return url + "/v1" if url == "https://api.openai.com" else url
    return "https://api.openai.com/v1"


OPENAI_BASE_URL = openai_base()

CODEX_PROFILE = _env("KARTIFY_CODEX_PROFILE", "notebook")
CODEX_TIMEOUT_S = int(_env("KARTIFY_CODEX_TIMEOUT", "150"))
CODEX_REASONING_EFFORT = _env("KARTIFY_REASONING_EFFORT", "low")
CODEX_MODEL_FALLBACKS = [m for m in _env("CODEX_MODEL_FALLBACKS", "gpt-6-sol").split(",") if m]
LLM_RETRIES = 1                                    # one extra try for timeouts / 5xx, never for a guardrail block

# ── Workflow ──────────────────────────────────────────────────────────────────────────────────────────────────
MAX_REVISIONS = int(_env("KARTIFY_MAX_REVISIONS", "2"))           # Critique Loop budget per turn
QUALITY_THRESHOLD = float(_env("KARTIFY_QUALITY_THRESHOLD", "0.8"))
AUTO_APPROVE_LIMIT = float(_env("KARTIFY_AUTO_APPROVE_LIMIT", "100"))   # refunds above this go to a human (RR-11)
PROMPTS_FROM_REGISTRY = _env("KARTIFY_PROMPTS_FROM_REGISTRY", "on") == "on"   # agent prompts: MLflow alias "production"
MAX_QUERY_CHARS = 800
POLICY_TOP_K = 4
# The local LLM guard runs when the gateway's guardrails do not (codex/openai modes). "on" forces it everywhere.
LOCAL_GUARD = _env("KARTIFY_LOCAL_GUARD", "auto")                # auto | on | off
LOG_FULL_PROMPTS = _env("KARTIFY_LOG_FULL_PROMPTS", "1") == "1"

# ── Workflow patterns, A/B and shadow tests (kartify/patterns.py, kartify/experiments.py, Admin page) ────────────
# Token prices for the cost estimate, USD per million tokens (defaults: gpt-4o-mini list prices).
PRICE_IN_PER_M = float(_env("KARTIFY_PRICE_IN_PER_M", "0.15"))
PRICE_OUT_PER_M = float(_env("KARTIFY_PRICE_OUT_PER_M", "0.60"))
# The Admin page changes how the app behaves for everyone. With a password set it asks for it; without one it is open
# locally and read-only on Render (RENDER is set there), so a public demo cannot be reconfigured by visitors.
ADMIN_PASSWORD = os.getenv("KARTIFY_ADMIN_PASSWORD", "")
# The Optuna Dashboard (optuna-dashboard) imports scikit-learn and SciPy: ~110 MB, more than Render's free 512 MB can
# spare. auto = on locally, off on Render; the Admin page draws its own Optuna charts either way.
OPTUNA_DASHBOARD = _env("KARTIFY_OPTUNA_DASHBOARD", "off" if os.getenv("RENDER") else "on")


def ensure_dirs() -> None:
    for d in (DATA_DIR, RUNS_DIR, RUNS_DIR / "logs", RUNS_DIR / "scenarios"):
        d.mkdir(parents=True, exist_ok=True)
