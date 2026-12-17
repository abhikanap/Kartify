"""Shared views of workflow-pattern runs: side-by-side comparison cards, diffs and score bars (chat + Admin)."""
from __future__ import annotations

import difflib
import json

import streamlit as st

from kartify import experiments, patterns
from ui.common import OUTCOME, chip, esc

ROLE = {"primary": ("🎯", "answered the customer"), "ab": ("🧪", "answered (A/B arm)"), "compare": ("⚖️", "comparison"),
        "shadow": ("👥", "shadow"), "eval": ("📋", "offline evaluation"), "tune": ("🎯", "Optuna trial")}


def pname(pid: str) -> str:
    p = patterns.PATTERNS.get(pid)
    return p.name if p else pid


def bar(label: str, value: float | None, good: float = 0.8) -> str:
    if value is None:
        return f'<div class="k-muted">{esc(label)}: -</div>'
    color = "#0B8A6F" if value >= good else ("#D97706" if value >= good - 0.2 else "#B4322A")
    return (f'<div style="display:flex;align-items:center;gap:6px;font-size:.78rem"><span style="width:92px">{esc(label)}</span>'
            f'<div style="flex:1;height:7px;background:rgba(148,163,184,.18);border-radius:5px"><div class="k-bar" '
            f'style="width:{100 * max(0, min(1, value)):.0f}%;height:7px;background:{color}"></div></div>'
            f'<span style="width:34px;text-align:right">{value:.2f}</span></div>')


def diff_html(a: str, b: str) -> str:
    """Word-level diff: removed words struck through in red, added words in green."""
    sa, sb = a.split(), b.split()
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, sa, sb).get_opcodes():
        if op == "equal":
            out.append(esc(" ".join(sa[i1:i2])))
        if op in ("delete", "replace"):
            out.append(f'<del style="background:rgba(180,50,42,.15);color:#B4322A">{esc(" ".join(sa[i1:i2]))}</del>')
        if op in ("insert", "replace"):
            out.append(f'<ins style="background:rgba(11,138,111,.15);color:#0B8A6F;text-decoration:none">'
                       f'{esc(" ".join(sb[j1:j2]))}</ins>')
    return " ".join(out)


def similarity(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a or "", b or "").ratio()


def card(r: dict, primary_reply: str | None = None, show_diff: bool = False):
    icon, role = ROLE.get(r["role"], ("•", r["role"]))
    head = (f'<div class="k-card"><h4>{icon} {esc(pname(r["pattern"]))}</h4>{chip(role, "blue")}'
            + (chip(f'arm {r["arm"]}', "violet") if r.get("arm") else "")
            + (chip("PASS", "green") if r["passed"] else chip("FAIL", "red"))
            + (chip(f"customer got: {OUTCOME.get(r['outcome'], ('', r['outcome']))[1]}", "red")
               if r["role"] in ("primary", "ab") and r.get("outcome") not in (None, "", "answered") else "")
            + chip(f'{(r["latency_s"] or 0):.1f}s') + chip(f'{r["llm_calls"] or 0} calls')
            + chip(f'{(r["input_tokens"] or 0) + (r["output_tokens"] or 0):,} tok')
            + chip(f'${(r["cost_usd"] or 0) * 1000:.2f}/1k turns'))
    if r.get("error"):
        st.markdown(head + f'<div class="k-muted">❌ {esc(r["error"][:300])}</div></div>', unsafe_allow_html=True)
        return
    body = (f'<div class="k-bubble-a" style="margin-right:0">{esc(r["reply"])}</div>'
            + bar("quality", r["quality"]) + bar("groundedness", r["groundedness"]) + bar("precision", r["precision"])
            + bar("completeness", r["completeness"], 0.7))
    if primary_reply is not None and r["role"] not in ("primary", "ab"):
        sim = similarity(primary_reply, r["reply"])
        body += f'<div class="k-muted">similarity to the answer the customer got: {sim:.0%}</div>'
        if show_diff:
            body += f'<div style="font-size:.85rem;margin-top:4px">{diff_html(primary_reply, r["reply"])}</div>'
    st.markdown(head + body + "</div>", unsafe_allow_html=True)
    steps = json.loads(r["steps"]) if isinstance(r.get("steps"), str) else (r.get("steps") or [])
    if steps:
        with st.popover(f"How {pname(r['pattern'])} worked ({len(steps)} steps)", width="stretch"):
            for s in steps:
                st.markdown(f"**{esc(s['name'])}** · `{s['kind']}` — {esc(s['summary'])}", unsafe_allow_html=True)
                if s.get("detail"):
                    st.json(s["detail"], expanded=False)


def comparison(rows: list[dict], key: str, allow_prefer: bool = True, show_diff: bool = True):
    """All runs of one turn side by side, the customer's answer first."""
    if not rows:
        return
    primary = next((r for r in rows if r["role"] in ("primary", "ab")), None)
    others = [r for r in rows if r is not primary]
    if not others:
        return
    best = max((r for r in rows if r["quality"] is not None), key=lambda r: (r["passed"], r["quality"]), default=None)
    with st.expander(f"⚖️ Workflow comparison · {len(rows)} patterns"
                     + (f" · best: {pname(best['pattern'])}" if best else ""), expanded=False):
        ordered = ([primary] if primary else []) + others
        for i in range(0, len(ordered), 3):
            cols = st.columns(3)
            for col, r in zip(cols, ordered[i:i + 3]):
                with col:
                    card(r, primary["reply"] if primary else None, show_diff)
                    if allow_prefer and not r.get("error"):
                        if st.button("👍 This one is best", key=f"pref-{key}-{r['id']}", width="stretch"):
                            experiments.prefer(r["session_id"], r["turn_index"], r["pattern"],
                                               [x["pattern"] for x in rows if x is not r and not x.get("error")])
                            st.toast(f"Saved: {pname(r['pattern'])} preferred. It counts in the Admin page's Elo ratings.")


def pattern_label(pid: str) -> str:
    p = patterns.PATTERNS[pid]
    return f"{p.name} · {p.calls} calls · {p.cost}"
