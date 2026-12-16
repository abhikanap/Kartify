"""Scenario results and model settings WITHOUT importing LangWatch Scenario / litellm (they need ~330 MB, more than
Render's free 512 MB instance can spare next to the app). The simulator page uses this module for history and only
imports scenarios.runner when a run is actually started."""
from __future__ import annotations

import json
import os
from pathlib import Path

from kartify import config as C, llm as L

PUBLISHED = Path(__file__).resolve().parent / "published"     # suite results shipped with the image (demo history)


def runs_enabled() -> bool:
    """A run needs ~330 MB more than a free Render instance can spare, so on Render it is off unless asked for."""
    return (os.getenv("KARTIFY_SIMULATOR_RUNS") or ("off" if os.getenv("RENDER") else "on")) != "off"


def model_config() -> dict:
    """litellm settings for the simulator + judge, matching how the agent reaches its model."""
    mode = L.mode()
    if mode == "gateway":
        # The gateway's pass-through route: /gateway/mlflow/v1 drops "additionalProperties" from nested tool schemas
        # (MLflow 3.18), and OpenAI then refuses the judge's strict finish_test tool with HTTP 400.
        return {"model": f"openai/{C.ENDPOINTS['simulator']}", "api_base": C.MLFLOW_TRACKING_URI.rstrip("/") + "/gateway/openai/v1",
                "api_key": "gateway-no-key", "via": f"AI Gateway · {C.ENDPOINTS['simulator']}"}
    if mode == "codex":
        from kartify import services
        services.start_bridge()
        return {"model": "openai/codex", "api_base": f"http://127.0.0.1:{C.BRIDGE_PORT}/v1", "api_key": services.bridge_token(),
                "via": "Codex bridge"}
    return {"model": f"openai/{C.OPENAI_MODEL}", "api_base": C.OPENAI_BASE_URL, "api_key": C.openai_key(),
            "via": f"OpenAI · {C.OPENAI_MODEL}"}


def describe_route() -> str:
    mode = L.mode()
    return {"gateway": f"AI Gateway · {C.ENDPOINTS['simulator']}", "codex": "Codex bridge",
            "openai": f"OpenAI · {C.OPENAI_MODEL}"}.get(mode, "-")


def latest_suites(n: int = 15) -> list[dict]:
    files = list((C.RUNS_DIR / "scenarios").glob("*.json")) + list(PUBLISHED.glob("*.json"))
    seen, out = set(), []
    for f in sorted(files, key=lambda p: p.name, reverse=True):
        if f.name in seen:
            continue
        seen.add(f.name)
        s = json.loads(f.read_text())
        s.setdefault("published", f.parent == PUBLISHED)
        out.append(s)
        if len(out) >= n:
            break
    return out


def suite_files() -> list[Path]:
    """Every suite result: local runs first, then the published ones (deduplicated by file name)."""
    seen, out = set(), []
    for f in sorted(list((C.RUNS_DIR / "scenarios").glob("*.json")) + list(PUBLISHED.glob("*.json")), key=lambda p: p.name):
        if f.name not in seen:
            seen.add(f.name)
            out.append(f)
    return out


def publish(suite_file: Path) -> Path:
    """Copy a suite result into scenarios/published/ (committed with the repo, shipped in the image), keeping the
    per-turn records the docs and the deck replay, with long prompts/responses trimmed."""
    s = json.loads(Path(suite_file).read_text())
    for r in s["rows"]:
        for t in r.get("turn_records", []):
            for c in t.get("calls", []):
                c.pop("schema", None)
                c["prompt"] = (c.get("prompt") or "")[-2600:]
                c["response_text"] = (c.get("response_text") or "")[:1600]
                if isinstance(c.get("parsed"), (dict, list)) and len(json.dumps(c["parsed"])) > 4000:
                    c["parsed"] = None
    PUBLISHED.mkdir(exist_ok=True)
    out = PUBLISHED / Path(suite_file).name
    out.write_text(json.dumps(s, indent=1))
    return out
