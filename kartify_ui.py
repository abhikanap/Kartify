"""🛒 Kartify Support - the Streamlit UI (pages and navigation).

Started through app.py (`streamlit run app.py`), which adds the /view/ docs route around this script.
Running this file directly (`streamlit run kartify_ui.py`) also works, just without /view/.

Pages: Customer chat · Scenario simulator (LangWatch) · Support desk (human-in-the-loop) · Policy library ·
Observability (MLflow + AI Gateway) · Admin (workflow patterns, A/B, shadow, Optuna; shown when the browser's
localStorage has is_kartify_admin=true) · MLflow lab (gateway, prompts, MCP, skills, evaluation) · Agentic lifecycle · Docs. See README.md for the three ways to run it (local full stack,
local Codex only, Render).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="Kartify Support", page_icon="🛒", layout="wide")

from ui import admin, admin_flag, chat, desk, docs, lifecycle, mlflow_lab, observability, policies, simulator  # noqa: E402

from kartify import embedded_mlflow, tracking  # noqa: E402

# The Admin page is listed only when the browser's localStorage has is_kartify_admin=true (ui/admin_flag.py). Otherwise
# it stays registered but hidden, so /admin still resolves and can explain how to switch it on.
show_admin = admin_flag.sync() is True
admin_page = st.Page(admin.page, title="Workflows & experiments", icon="🛠️", url_path="admin",
                     visibility="visible" if show_admin else "hidden")
nav = st.navigation({
    "Customer": [st.Page(chat.page, title="Customer chat", icon="💬", url_path="chat", default=True)],
    "Quality": [st.Page(simulator.page, title="Scenario simulator", icon="🧪", url_path="simulator"),
                st.Page(observability.page, title="Observability", icon="📈", url_path="observability")],
    "Operations": [st.Page(desk.page, title="Support desk", icon="🧑‍💼", url_path="desk"),
                   st.Page(policies.page, title="Policy library", icon="📚", url_path="policies")],
    **({"Admin": [admin_page]} if show_admin else {}),
    "Learn": [st.Page(mlflow_lab.page, title="MLflow lab", icon="🛰️", url_path="mlflow-lab"),
              st.Page(lifecycle.page, title="Agentic lifecycle", icon="🗺️", url_path="lifecycle"),
              st.Page(docs.page, title="Docs", icon="📖", url_path="docs")] + ([] if show_admin else [admin_page]),
})
tracking.BACKGROUND = True              # a page never waits for MLflow to start or wake up
nav.run()
embedded_mlflow.page_shown()             # in the container: MLflow starts after the first page, not next to it
tracking.connect_in_background()
