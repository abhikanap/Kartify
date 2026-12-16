"""Shared look and helpers for the Streamlit pages."""
from __future__ import annotations

import html
import json

import streamlit as st

from kartify import config as C, embedded_mlflow, llm, policy_rag, tracking

OUTCOME = {"answered": ("🟢", "answered"), "action_done": ("✅", "request created"), "decline": ("↩️", "declined"),
           "exit": ("👋", "conversation ended"), "escalated": ("🧑‍💼", "handed to a human"),
           "low_quality": ("🧑‍💼", "handed over (quality)"), "blocked": ("🛡️", "blocked by guardrail"),
           "injection": ("🛡️", "injection blocked"), "out_of_scope": ("🚫", "out of scope"),
           "other_order": ("🔒", "privacy: other order"), "invalid": ("✏️", "invalid input"), "error": ("❌", "error")}
STATUS_ICON = {"ok": "✅", "warn": "⚠️", "error": "❌"}
NODE_COLOR = {"input_guard": "#0E7490", "router": "#7C3AED", "specialists": "#0B8A6F", "responder": "#EA580C",
              "critique": "#B4322A", "revise": "#C2410C", "guard": "#0E7490", "action": "#1D4ED8", "escalate": "#BE185D",
              "finalize": "#334155", "graph": "#991B1B"}

CSS = """
<style>
:root { --k-orange:#EA580C; --k-ink:#0F172A; --k-muted:#64748B; --k-card:rgba(148,163,184,.08); --k-line:rgba(148,163,184,.25); }
.block-container { padding-top: 2.2rem; max-width: 1180px; }
@keyframes kfade { from {opacity:0; transform: translateY(6px);} to {opacity:1; transform:none;} }
@keyframes kflow { 0% {background-position: 0% 50%;} 100% {background-position: 200% 50%;} }
@keyframes kpulse { 0%,100% {box-shadow:0 0 0 0 rgba(234,88,12,.55);} 60% {box-shadow:0 0 0 7px rgba(234,88,12,0);} }
@keyframes kdash { to { stroke-dashoffset: -24; } }
.k-hero { display:flex; align-items:center; gap:16px; padding:14px 18px; border-radius:16px; margin-bottom:10px;
  background: linear-gradient(120deg, rgba(234,88,12,.14), rgba(124,58,237,.12), rgba(14,116,144,.14), rgba(234,88,12,.14));
  background-size: 200% 200%; animation: kflow 14s linear infinite; border:1px solid var(--k-line); }
.k-hero h1 { font-size: 1.55rem; margin:0; line-height:1.2; }
.k-hero p { margin:2px 0 0; color: var(--k-muted); font-size:.92rem; }
.k-live { width:9px; height:9px; border-radius:50%; background: var(--k-orange); display:inline-block; animation: kpulse 2.2s infinite; margin-right:6px; }
.k-sigil path, .k-sigil line, .k-sigil circle { stroke-dasharray: 6 6; animation: kdash 1.6s linear infinite; }
.k-sigil:hover path { animation-duration: .5s; }
.k-card { border:1px solid var(--k-line); background: var(--k-card); border-radius:14px; padding:12px 14px; margin:6px 0;
  animation: kfade .45s ease both; }
.k-card h4 { margin: 0 0 4px; font-size: 1rem; }
.k-chip { display:inline-block; padding:2px 9px; margin:2px 3px 2px 0; border-radius:999px; font-size:.76rem; font-weight:600;
  border:1px solid var(--k-line); background: rgba(234,88,12,.10); }
.k-chip.blue { background: rgba(29,78,216,.10); } .k-chip.green { background: rgba(11,138,111,.12); }
.k-chip.red { background: rgba(180,50,42,.12); } .k-chip.violet { background: rgba(124,58,237,.12); }
.k-step { display:flex; align-items:center; gap:8px; font-size:.86rem; padding:3px 0; animation: kfade .3s ease both; }
.k-bar { height:10px; border-radius:6px; opacity:.85; }
.k-muted { color: var(--k-muted); font-size:.84rem; }
.k-bubble-u { background: rgba(29,78,216,.10); border-radius: 12px 12px 3px 12px; padding:8px 12px; margin:4px 0 4px 18%; }
.k-bubble-a { background: rgba(234,88,12,.09); border-radius: 12px 12px 12px 3px; padding:8px 12px; margin:4px 18% 4px 0; }
.k-stage { border-left: 4px solid var(--k-orange); }
div[data-testid="stMetricValue"] { font-size: 1.45rem; }
</style>
"""

SIGIL = """<svg class="k-sigil" width="46" height="46" viewBox="0 0 46 46" fill="none" stroke="#EA580C" stroke-width="2.2"
 stroke-linecap="round"><circle cx="23" cy="23" r="19" stroke-opacity=".35"/><path d="M11 17h5l4 14h12l3-10H18"/>
<circle cx="21" cy="35" r="1.8" fill="#EA580C"/><circle cx="30" cy="35" r="1.8" fill="#EA580C"/>
<line x1="33" y1="11" x2="37" y2="7" stroke="#7C3AED"/><line x1="36" y1="14" x2="41" y2="13" stroke="#7C3AED"/></svg>"""


def page_header(title: str, subtitle: str):
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(f'<div class="k-hero">{SIGIL}<div><h1>{html.escape(title)}</h1><p><span class="k-live"></span>'
                f'{html.escape(subtitle)}</p></div></div>', unsafe_allow_html=True)


def chip(text: str, color: str = "") -> str:
    return f'<span class="k-chip {color}">{html.escape(str(text))}</span>'


def esc(x) -> str:
    return html.escape(str(x))


@st.cache_data(ttl=30, show_spinner=False)
def mode_info() -> dict:
    return llm.describe()


@st.cache_data(ttl=120, show_spinner=False)
def openai_check() -> str:
    return llm.check_openai()


OPENAI_STATES = {
    "ok": "✅ Connected: the API accepted the key",
    "no_key": "⛔ OPENAI_API_KEY is not set, so chat cannot answer",
    "rejected": "⛔ The API rejected OPENAI_API_KEY (401). Check the key, and that OPENAI_API_BASE is the endpoint it belongs to",
    "unreachable": "⚠️ Cannot reach the API. Check OPENAI_API_BASE (it usually ends in /v1)",
    "unknown": "ℹ️ The API answered, but the key could not be checked. Send a message to test it",
}


def mlflow_status():
    """MLflow line of the sidebar. While the server starts or wakes up it checks again by itself."""
    if tracking.status()["state"] != "connecting":
        _mlflow_line()
    else:
        _mlflow_waiting()


def _mlflow_line():
    if tracking.status()["state"] == "on":
        st.markdown(f"📈 [MLflow UI]({tracking.ui_url()}) · tracing on")
    else:
        st.caption("📈 MLflow tracing off (set MLFLOW_TRACKING_URI, or KARTIFY_EMBED_MLFLOW=on)")


@st.fragment(run_every=10)
def _mlflow_waiting():
    if tracking.status()["state"] == "connecting":
        failed = embedded_mlflow.status()["state"] == "failed"
        st.caption("📈 MLflow stopped; see Observability" if failed else "📈 MLflow is starting… tracing switches on by itself")
    else:
        st.rerun()


def sidebar_status():
    info = mode_info()
    with st.sidebar:
        st.markdown("#### ⚙️ Runtime")
        m = info["mode"]
        label = {"gateway": "🛰️ MLflow AI Gateway", "codex": "💻 Local Codex CLI", "openai": "☁️ OpenAI API",
                 "none": "⛔ no model configured"}[m]
        (st.success if m != "none" else st.error)(label)
        if m == "gateway":
            st.caption(f"Guardrails in the gateway · endpoints: {', '.join(C.ENDPOINTS[r] for r in ('router', 'responder', 'critic'))}")
        elif m == "codex":
            st.caption("ChatGPT subscription via `codex exec` · local LLM guard")
        elif m == "openai":
            st.caption(f"{C.OPENAI_MODEL} · local LLM guard")
            gw = embedded_mlflow.gateway_status()["state"]
            if gw != "off":
                st.caption("🛰️ AI Gateway unavailable: calling the API directly" if gw == "failed" else
                           "🛰️ AI Gateway is starting… chat switches to it by itself")
            state = openai_check()
            (st.error if state in ("no_key", "rejected") else st.caption)(OPENAI_STATES[state])
        else:
            st.caption("Set OPENAI_API_KEY, install the Codex CLI, or run `scripts/dev.sh`.")
        mlflow_status()
        st.caption(f"🗓️ Store date: **{C.STORE_DATE:%d %B %Y}** (simulated)")


def clause_popover(cid: str):
    c = policy_rag.clause(cid)
    if not c:
        return
    with st.popover(f"📜 {cid}"):
        st.markdown(f"**{cid} · {c.title}**  \n_{c.doc_title}_")
        st.write(c.text)


def json_block(obj, expanded=False):
    st.json(json.loads(json.dumps(obj, default=str)), expanded=expanded)
