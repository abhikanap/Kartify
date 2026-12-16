"""What Kartify publishes to MLflow's registries, next to the prompts (prompts.py) and the gateway (gateway.py).

    MCP Registry     the Kartify MCP server (mcp_server.py): its tools, its address, alias "production"
    Skill Registry   skills/*/SKILL.md: instructions a coding agent can pull (Claude Code, Codex, ...), alias "production"

Safe to run again: an unchanged server or skill is not registered twice. MLflow marks both registries as experimental.
"""
from __future__ import annotations

import hashlib
import os

from kartify import config as C, mcp_server
from kartify.logging_setup import get_logger

log = get_logger("kartify.registry")
SKILLS_DIR = C.ROOT / "skills"


def app_url() -> str:
    return (os.getenv("KARTIFY_PUBLIC_URL") or os.getenv("RENDER_EXTERNAL_URL") or "http://localhost:8501").rstrip("/")


def register_mcp() -> str:
    import mlflow.genai as g
    from mlflow.entities.mcp_server import MCPTool
    from mlflow.exceptions import MlflowException
    url = app_url() + "/mcp"
    try:
        g.get_mcp_server_version(mcp_server.NAME, mcp_server.VERSION)
    except MlflowException:
        g.register_mcp_server(
            {"name": mcp_server.NAME, "version": mcp_server.VERSION, "title": "Kartify support tools",
             "description": "Read-only order facts, eligibility decisions and policy clauses",
             "remotes": [{"type": "streamable-http", "url": url}]},
            status="active", tools=[MCPTool.from_dict(t) for t in mcp_server.TOOLS])
        g.set_mcp_server_alias(mcp_server.NAME, "production", mcp_server.VERSION)
    if not any(e.url == url for e in g.search_mcp_access_endpoints(server_name=mcp_server.NAME)):
        g.create_mcp_access_endpoint(server_name=mcp_server.NAME, url=url, server_alias="production")
    return url


def register_skills() -> dict:
    """{name: version}. A skill gets a new version only when its files changed."""
    import mlflow
    import mlflow.genai as g
    client, out = mlflow.MlflowClient(), {}
    known = {s.name: s for s in g.search_skills()}
    for folder in sorted(p.parent for p in SKILLS_DIR.glob("*/SKILL.md")):
        digest = hashlib.sha256(b"".join(f.read_bytes() for f in sorted(folder.rglob("*")) if f.is_file())).hexdigest()[:16]
        old = known.get(folder.name)
        if old is not None and (old.tags or {}).get("kartify.digest") == digest:
            out[folder.name] = "unchanged"
            continue
        v = g.register_skill(source=str(folder))
        client.set_skill_tag(name=folder.name, key="kartify.digest", value=digest)
        client.set_skill_alias(name=folder.name, alias="production", version=v.version)
        out[folder.name] = v.version
    return out


def publish_all() -> dict:
    """Never raises: these registries are extras, the agent works without them."""
    out = {}
    for name, fn in (("mcp", register_mcp), ("skills", register_skills)):
        try:
            out[name] = fn()
        except Exception as exc:
            log.warning("%s registry skipped: %s: %s", name, type(exc).__name__, str(exc)[:300])
            out[name] = f"skipped ({type(exc).__name__})"
    return out
