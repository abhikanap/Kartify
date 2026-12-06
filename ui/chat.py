"""💬 Customer chat: pick a customer and an order, chat, and see exactly how every answer was produced."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from kartify import config as C, store, tracking
from kartify.graph import Session, run_turn
from kartify.logging_setup import preview
from ui.common import (NODE_COLOR, OUTCOME, STATUS_ICON, chip, clause_popover, esc, json_block, page_header,
                       sidebar_status)

QUICK = ["Where is my order?", "Can I return it?", "It arrived damaged.", "I want a refund.", "When will my refund arrive?",
         "I want to talk to a human."]


def _reset():
    for k in ("k_session", "k_orders", "k_cust", "k_msgs"):
        st.session_state.pop(k, None)


def render_explain(rec: dict, res: dict, key: str):
    """'How this answer was made' - timeline, evidence, critique loop, model calls, MLflow."""
    t = rec["totals"]
    icon, label = OUTCOME.get(rec["outcome"], ("•", rec["outcome"]))
    with st.expander(f"🔍 How this answer was made · {icon} {label} · {rec['duration_s']:.1f}s · {t['llm_calls']} model "
                     f"call(s) · {t['input_tokens'] + t['output_tokens']:,} tokens"):
        tabs = st.tabs(["⏱️ Timeline", "📎 Evidence", "🔁 Critique loop", "🧠 Model calls", "📈 MLflow"])
        with tabs[0]:
            total = max(rec["duration_s"], 0.1)
            for s in rec["steps"]:
                color = NODE_COLOR.get(s["kind"], "#64748B")
                left = 100 * s.get("start_s", 0) / total
                width = max(1.2, 100 * s["duration_s"] / total)
                st.markdown(
                    f'<div class="k-step"><div style="width:150px">{STATUS_ICON.get(s["status"], "•")} <b>{esc(s["node"])}</b></div>'
                    f'<div style="flex:1;position:relative;height:10px;background:rgba(148,163,184,.12);border-radius:6px">'
                    f'<div class="k-bar" style="position:absolute;left:{left:.1f}%;width:{width:.1f}%;background:{color}"></div></div>'
                    f'<div style="width:60px;text-align:right">{s["duration_s"]:.1f}s</div></div>'
                    f'<div class="k-muted" style="margin:0 0 4px 158px">{esc(preview(s["error"] or s["summary"], 220))}</div>',
                    unsafe_allow_html=True)
        with tabs[1]:
            ev = (res or {}).get("evidence") or {}
            if not ev:
                st.caption("No evidence pack for this turn (answered by a guard, an action or a canned reply).")
            else:
                d = ev.get("decision")
                if d:
                    st.markdown(f"**Decision (policy engine, code)** {chip(d['outcome'], 'violet')} "
                                f"{chip('eligible' if d['eligible'] else 'not eligible', 'green' if d['eligible'] else 'red')}"
                                + (chip(f"refund ${d['refund_amount']:.2f}", 'blue') if d.get('refund_amount') is not None else "")
                                + (chip("needs human approval", "red") if d.get("needs_approval") else ""), unsafe_allow_html=True)
                    st.write(d["summary"])
                    if d.get("conditions"):
                        st.caption("Conditions: " + "; ".join(d["conditions"]))
                st.markdown("**Order facts (computed in code)**")
                st.dataframe(pd.DataFrame(ev.get("facts", []))[["id", "text"]], hide_index=True, width="stretch")
                st.markdown("**Policy clauses retrieved**")
                st.dataframe(pd.DataFrame([{"id": c["id"], "title": c["title"], "why": c["why"], "score": c["score"],
                                            "document": c["doc"]} for c in ev.get("clauses", [])]),
                             hide_index=True, width="stretch")
        with tabs[2]:
            drafts = (res or {}).get("drafts") or []
            if not drafts:
                st.caption("No draft was critiqued in this turn.")
            for d in drafts:
                c = d["crit"]
                st.markdown(f"**Draft {d['n']}** · {'✅ PASS' if d['passed'] else '❌ FAIL'} · groundedness "
                            f"{c['groundedness']:.2f} · precision {c['precision']:.2f} · completeness {c['completeness']:.2f}"
                            f" · policy {'ok' if c['policy_ok'] else 'NOT ok'}")
                st.markdown(f'<div class="k-bubble-a">{esc(d["reply"])}</div>', unsafe_allow_html=True)
                if d.get("changes"):
                    st.caption("Reviser changes: " + "; ".join(d["changes"]))
                if c["claims"]:
                    st.dataframe(pd.DataFrame([{"supported": "✅" if x["supported"] else "❌", "claim": x["claim"],
                                                "evidence": ", ".join(x["evidence_ids"])} for x in c["claims"]]),
                                 hide_index=True, width="stretch")
                issues = d["det_issues"] + c["issues"]
                if issues:
                    st.warning("Issues sent to the reviser:\n\n" + "\n".join(f"- {i}" for i in issues))
        with tabs[3]:
            calls = rec["calls"]
            if not calls:
                st.caption("No model calls: this turn was handled by code only.")
            else:
                labels = [f"{i}. {'✅' if c['ok'] else '❌'} {c['node']} · {c['role']}"
                          + (f" → {c['endpoint']}" if c["endpoint"] else "") + f" · {c['duration_s']:.1f}s · in "
                          f"{c['usage'].get('input_tokens', 0):,} / out {c['usage'].get('output_tokens', 0):,}"
                          for i, c in enumerate(calls, 1)]
                pick = st.selectbox("Inspect a call", labels, key=f"pick-{key}")
                c = calls[labels.index(pick)]
                a, b, m = st.tabs(["Prompt", "Response", "Meta"])
                a.code(c["prompt"], language="text", wrap_lines=True)
                if c["error"]:
                    b.error(c["error"])
                else:
                    b.json(c["parsed"]) if isinstance(c["parsed"], (dict, list)) else b.code(c["response_text"], wrap_lines=True)
                m.json({k: c[k] for k in ("call_id", "mode", "endpoint", "model", "started_at", "attempts", "http_status",
                                          "usage", "guardrail", "gateway_caller", "schema_name")})
        with tabs[4]:
            tid = rec.get("mlflow_trace_id")
            if not tid:
                st.caption("MLflow tracing is off for this run.")
            else:
                st.markdown(f"Trace **`{tid}`** · [open in MLflow]({tracking.ui_url('#/experiments/' + str(tracking.experiment_id()) + '/traces?selectedEvaluationId=' + tid)})")
                if st.button("Show the AI Gateway traces for this turn (guardrail spans)", key=f"gw-{key}"):
                    rows = []
                    for g in tracking.gateway_traces_for(tid):
                        rows.append({"gateway trace": g.info.trace_id, "state": str(g.info.state).split(".")[-1],
                                     "spans": " → ".join(s.name for s in sorted(g.data.spans, key=lambda s: s.start_time_ns)),
                                     "ms": g.info.execution_duration})
                    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch") if rows else \
                        st.caption("No gateway traces found yet (they are written a few seconds after the call).")


def page():
    page_header("Kartify Customer Support", "Multi-agent order assistant · returns & refunds · every step traced")
    sidebar_status()
    ss = st.session_state
    with st.sidebar:
        st.divider()
        show = st.toggle("Show how each answer was made", value=True)
        if ss.get("k_session"):
            s: Session = ss.k_session
            st.markdown(f"**Session** `{s.session_id}` · {s.customer_id} · {s.order_id}")
            if s.turns:
                calls = sum(t["totals"]["llm_calls"] for t in s.turns)
                secs = sum(t["duration_s"] for t in s.turns)
                a, b = st.columns(2)
                a.metric("Turns", len(s.turns)); b.metric("Model calls", calls)
                a.metric("Time", f"{secs:.0f}s"); b.metric("Revisions", sum(t.get("revisions", 0) or 0 for t in s.results))
            if s.mlflow_run_id:
                st.markdown(f"[Session run in MLflow]({tracking.ui_url('#/experiments/' + str(tracking.experiment_id()) + '/runs/' + s.mlflow_run_id)})")
            if st.button("🔄 New session", width="stretch"):
                s.close()
                _reset()
                st.rerun()

    if not ss.get("k_session"):
        c1, c2 = st.columns([2, 3])
        with c1:
            st.markdown("##### 1 · Who is the customer?")
            customers = store.all_customers()
            cust = st.selectbox("Customer ID", customers, index=customers.index("C1010") if "C1010" in customers else 0)
            st.caption("The demo signs you in as this customer. The agent can only see this customer's orders (ES-4).")
        with c2:
            st.markdown("##### 2 · Which order?")
            df = store.customer_orders(cust)
            df["delivered"] = df["actual_delivery"].fillna("—")
            view = df[["order_id", "product_description", "order_status", "payment_status", "price_paid", "expected_delivery", "delivered"]]
            sel = st.dataframe(view, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
                               column_config={"price_paid": st.column_config.NumberColumn("price", format="$%.2f")})
            rows = sel.selection.rows if sel and sel.selection else []
            order = view.iloc[rows[0]]["order_id"] if rows else view.iloc[0]["order_id"]
            st.caption(f"Selected: **{order}** (click a row to choose another)")
        if st.button(f"💬 Start chat about {order}", type="primary", width="stretch"):
            ss.k_session = Session(cust, order, source="chat")
            ss.k_msgs = [{"role": "assistant", "content": f"Hi! I'm Kartify's support assistant. How can I help with order **{order}**?"}]
            st.rerun()
        st.divider()
        st.markdown("##### Good demo pairs (store date 25 July)")
        st.markdown(" ".join(chip(x) for x in ["C1010·O40327 chair, delivered late", "C1014·O75592 speaker, returnable",
                                                "C1016·O81247 monitor >$100", "C1017·O63257 kettle (opened fee)",
                                                "C1019·O91604 warranty", "C1008·O74260 lost parcel", "C1011·O67104 failed payment",
                                                "C1004·O17855 delayed"]), unsafe_allow_html=True)
        return

    s: Session = ss.k_session
    for i, m in enumerate(ss.k_msgs):
        with st.chat_message(m["role"], avatar="🛒" if m["role"] == "assistant" else None):
            st.markdown(m["content"])
            if m.get("turn") is not None:
                rec, res = s.turns[m["turn"]], s.results[m["turn"]]
                cites = res.get("citations") or []
                clause_ids = [c for c in cites if "-" in c]
                if clause_ids:
                    cols = st.columns(min(6, len(clause_ids)) + 1)
                    cols[0].caption("Sources")
                    for col, cid in zip(cols[1:], clause_ids[:6]):
                        with col:
                            clause_popover(cid)
                if show:
                    render_explain(rec, res, f"{s.session_id}-{m['turn']}")
                fb = st.feedback("thumbs", key=f"fb-{s.session_id}-{m['turn']}")
                if fb is not None and not m.get("fb_logged"):
                    tracking.log_feedback(rec.get("mlflow_trace_id"), "customer_thumbs_up", bool(fb), "HUMAN",
                                          f"customer:{s.customer_id}")
                    m["fb_logged"] = True
                    st.toast("Thanks! Feedback saved to the MLflow trace." if rec.get("mlflow_trace_id") else "Thanks!")

    if s.ended:
        st.info("This conversation has ended. Use **New session** in the sidebar to start again.")
        return

    query = None
    if s.pending:
        st.markdown(f'<div class="k-card"><b>Waiting for your confirmation</b> · {esc(s.pending["action"].replace("_", " "))}'
                    f'</div>', unsafe_allow_html=True)
        a, b, _ = st.columns([1, 1, 3])
        if a.button("✅ Yes, raise it", type="primary"):
            query = "Yes please"
        if b.button("✋ No, thanks"):
            query = "No"
    pick = st.pills("Try", QUICK, key=f"quick-{len(s.turns)}", label_visibility="collapsed")
    typed = st.chat_input("Ask about your order…")
    query = query or typed or pick
    if not query:
        return
    ss.k_msgs.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)
    with st.chat_message("assistant", avatar="🛒"):
        with st.status("Thinking…", expanded=True) as live:
            def on_step(node, trace):
                if trace.steps:
                    x = trace.steps[-1]
                    live.write(f"{STATUS_ICON.get(x['status'], '•')} **{x['node']}** · {x['duration_s']:.1f}s — "
                               f"{preview(x['error'] or x['summary'], 120)}")
                    live.update(label=f"{x['node']} done…")
            final, trace = run_turn(s, query, on_step=on_step)
            icon, label = OUTCOME.get(trace.outcome, ("•", trace.outcome))
            live.update(label=f"{icon} {label} · {trace.duration_s:.1f}s", state="error" if trace.outcome == "error" else "complete",
                        expanded=False)
    ss.k_msgs.append({"role": "assistant", "content": trace.final_response, "turn": len(s.turns) - 1})
    st.rerun()
