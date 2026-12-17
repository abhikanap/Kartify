"""Kartify Support - run it with ONE command, locally or on Render:

    streamlit run app.py                    # UI at http://localhost:8501 + docs at http://localhost:8501/view/
    scripts/dev.sh app                      # the same, with the local MLflow tracking URI set
    uvicorn app:app --port 8501             # also works (plain ASGI server)

This file is the entry point: it wraps the Streamlit UI (kartify_ui.py) in st.App - Streamlit's ASGI app - so the same
server and port also serve the generated docs as real web pages. `streamlit run app.py` detects the `app = st.App(...)`
below automatically.

Routes added next to Streamlit (st.App, Streamlit >= 1.5x, Starlette-based):
    /view/                                   index of the documents
    /view/langgraph_workflow.html            the LangGraph workflow, end to end
    /view/architecture/index.html            interactive architecture (+ /view/architecture/svg/*.svg)
    /view/Kartify_Agentic_Lifecycle_Presentation.html
    /mcp                                     Kartify's read-only tools for MCP clients
    /mlflow/                                 the embedded MLflow UI, read-only
    /optuna/                                 the Optuna Dashboard for workflow experiments (KARTIFY_OPTUNA_DASHBOARD=on)

Only .html / .svg / .drawio files inside docs/ are served (allow-list + path check), with the right content type, so
the pages render in a new browser tab and their relative links to each other just work.
"""
from __future__ import annotations

import os
from pathlib import Path

import streamlit as st
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, PlainTextResponse, RedirectResponse
from starlette.routing import Mount, Route

from kartify import embedded_mlflow

ROOT = Path(__file__).resolve().parent
DOCS = (ROOT / "docs").resolve()
ALLOWED = {".html": "text/html; charset=utf-8", ".svg": "image/svg+xml", ".drawio": "application/xml"}
PAGES = [("langgraph_workflow.html", "🔀 LangGraph workflow", "Every node, edge, state key, prompt, schema and package, with real replays"),
         ("patterns/index.html", "🧩 Workflow patterns", "Ten patterns compared on every question; a page per pattern with replays"),
         ("architecture/index.html", "🏗️ Architecture", "Four live diagrams; play a flow, build the system up stage by stage"),
         ("Kartify_Agentic_Lifecycle_Presentation.html", "🎞️ Presentation", "31 slides through the 8 lifecycle stages")]

embedded_mlflow.start()      # no-op unless KARTIFY_EMBED_MLFLOW=on (Docker/Render) and no external MLFLOW_TRACKING_URI
# Only now: kartify.config reads MLFLOW_TRACKING_URI when first imported, and start() has just set it.
from kartify import config as C  # noqa: E402
os.environ["KARTIFY_DOCS_ROUTE"] = "/view"          # tells the UI that "open in a new tab" links will work


async def view(request: Request):
    rel = request.path_params.get("path", "")
    if rel in ("", "/"):
        items = "".join(f'<li><a href="/view/{p}">{t}</a><br><small>{d}</small></li>' for p, t, d in PAGES if (DOCS / p).exists())
        return HTMLResponse(f"""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Kartify docs</title><body style="font:16px/1.6 system-ui;max-width:720px;margin:40px auto;padding:0 20px;background:#0b1220;color:#e7eef8">
<h1>🛒 Kartify Support · docs</h1><ul style="list-style:none;padding:0;display:grid;gap:14px">{items}</ul>
<p><a href="/" style="color:#f97316">← back to the app</a></p></body>""".replace("<a href", '<a style="color:#f97316;font-weight:700" href'))
    target = (DOCS / rel).resolve()
    if not str(target).startswith(str(DOCS) + os.sep):                  # path traversal (../, %2e%2e, symlinks)
        return PlainTextResponse("Not found", status_code=404)
    if target.is_dir() and (target / "index.html").is_file():
        return RedirectResponse(f"/view/{target.relative_to(DOCS).as_posix()}/index.html")
    if target.suffix not in ALLOWED:                                     # allow-list: .html .svg .drawio only
        return PlainTextResponse("Not found", status_code=404)
    if not target.is_file():
        return PlainTextResponse("Not found - build the docs first (see README)", status_code=404)
    return FileResponse(target, media_type=ALLOWED[target.suffix], headers={"Cache-Control": "no-cache"})


async def mcp_endpoint(request: Request):
    from kartify import mcp_server                                      # after start(): it reads kartify.config
    return await mcp_server.endpoint(request)


def _optuna_dashboard():
    from kartify.optuna_lab import LazyDashboard                       # light: the dashboard itself loads on first use
    return LazyDashboard()


app = st.App(str(ROOT / "kartify_ui.py"), routes=[
    Route("/view", view), Route("/view/{path:path}", view),
    # Kartify's read-only tools for MCP clients (kartify/mcp_server.py)
    Route("/mcp", mcp_endpoint, methods=["GET", "POST", "DELETE"]),
    # MLflow UI of the embedded server, read-only (kartify/embedded_mlflow.py)
    Route("/mlflow", embedded_mlflow.proxy), Route("/mlflow/{path:path}", embedded_mlflow.proxy, methods=["GET", "POST"]),
    # Optuna Dashboard over the workflow studies (kartify/optuna_lab.py), loaded on the first request
    *([Mount("/optuna", app=_optuna_dashboard())] if C.OPTUNA_DASHBOARD == "on" else [])])
