"""🛠️ Admin: choose the workflow pattern, run A/B, canary and shadow tests, compare and evaluate patterns, tune with Optuna.

What changes here changes the app for everyone: new chat sessions use the default pattern or their A/B arm, shadow
patterns run after each answer, and chats can show side-by-side comparisons. The page is shown only when the browser's
localStorage has is_kartify_admin=true (ui/admin_flag.py); with KARTIFY_ADMIN_PASSWORD set, its controls also need the password.
"""
from __future__ import annotations

import hmac
import os
import json
import time

import altair as alt
import pandas as pd
import streamlit as st

from kartify import config as C, experiments as X, history, llm, patterns
from ui import admin_flag
from ui.common import chip, esc, page_header, sidebar_status
from ui.workflows import card, diff_html, pattern_label, pname, similarity

PALETTE = ["#EA580C", "#7C3AED", "#0E7490", "#0B8A6F", "#B4322A", "#1D4ED8", "#BE185D", "#D97706", "#334155", "#65A30D"]
COLOR = alt.Scale(domain=patterns.ORDER, range=PALETTE)
ROLES = {"primary": "answered customers", "ab": "A/B arms", "compare": "in-chat comparisons", "shadow": "shadow",
         "eval": "offline evaluation", "tune": "Optuna trials"}


def _gate() -> bool:
    """True when the controls can be changed: the Admin view is on in this browser (localStorage is_kartify_admin=true)
    and, if KARTIFY_ADMIN_PASSWORD is set, the password was entered in this session."""
    ss = st.session_state
    if not admin_flag.is_admin():
        return False
    if C.ADMIN_PASSWORD:
        if ss.get("admin_ok"):
            return True
        with st.form("admin-login"):
            pw = st.text_input("Admin password", type="password")
            if st.form_submit_button("Unlock") and hmac.compare_digest(pw.encode(), C.ADMIN_PASSWORD.encode()):
                ss.admin_ok = True
                st.rerun()
        st.info("🔒 Read-only until you enter the admin password (KARTIFY_ADMIN_PASSWORD).")
        return False
    return True


def _admin_off(state: bool | None):
    if state is None:
        st.caption("⏳ Checking this browser's admin setting…")
        return
    st.info(f"🛠️ The Admin view is off in this browser (the default: localStorage `{admin_flag.KEY}` = `false`). To "
            "switch it on, set it to `true`: run the line below in the browser console, edit the value in DevTools → "
            "Application → Local Storage, or add `?admin=on` to the address. `?admin=off` sets it back to `false`.")
    st.code(f"localStorage.setItem('{admin_flag.KEY}', 'true')", language="javascript")


def _learn_url(pid: str) -> str:
    """The pattern's page (docs/patterns/<id>.html): a real page under /view with app.py, else the Docs page."""
    route = os.getenv("KARTIFY_DOCS_ROUTE", "")
    return f"{route}/patterns/{pid}.html" if route else f"/docs?doc=patterns&p={pid}"


def _fmt_p(p: float | None) -> str:
    return "-" if p is None or p != p else ("<0.001" if p < 0.001 else f"{p:.3f}")


def page():
    page_header("Admin · workflows & experiments", "Default pattern · A/B and canary tests · shadow tests · comparisons · Optuna")
    sidebar_status()
    if not admin_flag.is_admin():
        _admin_off(st.session_state.get("is_admin"))
        return
    X.ensure_published()
    edit = _gate()
    t1, t2, t3, t4, t5 = st.tabs(["🧩 Workflows", "🧪 A/B testing", "👥 Shadow testing", "📊 Compare & evaluate", "🎯 Optuna"])
    with t1:
        workflows_tab(edit)
    with t2:
        ab_tab(edit)
    with t3:
        shadow_tab(edit)
    with t4:
        compare_tab(edit)
    with t5:
        optuna_tab(edit)


# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Workflows
# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
def workflows_tab(edit: bool):
    stt = X.settings()
    exp = X.running_experiment()
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown("##### Default workflow for new chats")
        pick = st.selectbox("Pattern", patterns.ORDER, index=patterns.ORDER.index(stt["default_pattern"]),
                            format_func=pattern_label, disabled=not edit, label_visibility="collapsed")
        if exp:
            st.caption(f"🧪 While A/B test {exp['experiment_id']} runs, new chats use its arms instead.")
    with c2:
        st.markdown("##### Behaviour")
        compare = st.toggle("Let chats compare workflows side by side", stt["compare_in_chat"], disabled=not edit)
        learn = st.toggle("Learning patterns write to their memories", stt["learning_enabled"], disabled=not edit,
                          help="Voyager adds skills, the skill builder adds SOPs, Reflexion adds lessons.")
    params = dict(stt["pattern_params"])
    with st.expander("Pattern settings"):
        for pid, p in patterns.PATTERNS.items():
            if not p.params:
                continue
            cur = X.params_for(pid, stt)
            cols = st.columns(len(p.params) + 1)
            cols[0].markdown(f"**{p.name}**")
            params[pid] = {k: cols[i + 1].number_input(k, 0, 7, int(cur[k]), key=f"param-{pid}-{k}", disabled=not edit)
                           for i, k in enumerate(p.params)}
    if edit and st.button("💾 Save", type="primary"):
        X.save_settings(default_pattern=pick, compare_in_chat=compare, learning_enabled=learn, pattern_params=params)
        st.toast(f"Saved: new chats use {pname(pick)}.")
        st.rerun()

    board = {r["pattern"]: r for r in X.leaderboard()}
    st.markdown("##### The patterns")
    st.caption("Every pattern starts from the same evidence pack (order facts, the policy engine's decision, retrieved "
               "clauses) and is graded by the same critic and code verifier. Decisions, actions and guardrails stay in code.")
    for i in range(0, len(patterns.ORDER), 2):
        cols = st.columns(2)
        for col, pid in zip(cols, patterns.ORDER[i:i + 2]):
            p = patterns.PATTERNS[pid]
            b = board.get(pid)
            with col, st.container(border=True):
                st.markdown(f"**{p.name}**" + (" · ⭐ default" if pid == stt["default_pattern"] else ""))
                st.markdown(chip(p.family, "violet") + chip(f"{p.calls} calls", "blue") + chip(f"cost {p.cost}")
                            + (chip("learns", "green") if p.learns else ""), unsafe_allow_html=True)
                st.caption(p.idea)
                st.graphviz_chart(patterns.dot(pid), width="stretch")
                if b:
                    st.caption(f"Measured: {b['runs']} runs · pass {b['pass_rate']:.0%} · quality "
                               f"{(b['quality'] or 0):.2f} · p50 {b['latency_p50']:.1f}s · {b['llm_calls']:.1f} calls · "
                               f"${b['cost_per_turn'] * 1000:.2f}/1k turns")
                st.caption(f"Best for: {p.best_for}")
                st.markdown(f"[📖 Learn this pattern: flow, real replays, prompts, code]({_learn_url(pid)})")

    st.markdown("##### What the learning patterns have learned")
    mem = patterns.memories(limit=500)
    if not mem:
        st.caption("Nothing yet: Voyager, the skill builder and Reflexion fill this as they answer.")
    else:
        df = pd.DataFrame([{"id": m["id"], "kind": m["kind"], "intent": m["intent"], "decision": m["decision"], "name": m["name"],
                            "uses": m["uses"], "passed": m["successes"], "source": m["source"],
                            "content": json.dumps(m["content"])[:300]} for m in mem])
        st.dataframe(df, hide_index=True, width="stretch")
        cov = df[df.kind == "skill"].groupby("intent").size()
        intents = sorted({r["intent"] for r in X.runs() if r["intent"]})
        todo = [i for i in intents if i not in cov.index]
        if todo:
            st.caption("Voyager curriculum, intents with no skill yet: " + ", ".join(todo))
        if edit:
            a, b, c = st.columns(3)
            for col, kind in zip((a, b, c), ("skill", "sop", "lesson")):
                if col.button(f"Clear {kind}s", width="stretch"):
                    patterns.forget(kind)
                    st.rerun()


# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
# A/B testing
# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
def ab_tab(edit: bool):
    exp = X.running_experiment()
    if exp:
        share = X.treatment_share(exp)
        st.markdown(f'<div class="k-card"><h4>🟢 Running · {esc(exp["name"])}</h4>{chip(exp["experiment_id"])}'
                    f'{chip("A " + pname(exp["control"]), "blue")}{chip("B " + pname(exp["treatment"]), "violet")}'
                    f'{chip(exp["allocation"])}{chip(f"{share:.0f}% of new sessions to B", "green")}'
                    + (chip(f'auto-rollback if quality drops > {exp["rollback_drop"]:.2f}', "red") if exp["auto_rollback"] else "")
                    + "</div>", unsafe_allow_html=True)
        if edit:
            a, b, c, d = st.columns(4)
            if exp["allocation"] == "canary" and exp["traffic_pct"] < 100:
                nxt = X.next_canary_step(exp["traffic_pct"])
                if a.button(f"⏫ Ramp to {nxt:g}%", type="primary", width="stretch"):
                    X.update_experiment(exp["experiment_id"], traffic_pct=nxt, why="canary ramp")
                    st.rerun()
            new_pct = b.number_input("Treatment %", 0.0, 100.0, float(exp["traffic_pct"]), 1.0,
                                     disabled=exp["allocation"] == "bandit", label_visibility="collapsed")
            if b.button("Set %", width="stretch", disabled=exp["allocation"] == "bandit"):
                X.update_experiment(exp["experiment_id"], traffic_pct=new_pct, why="set by admin")
                st.rerun()
            if c.button("⏸️ Pause", width="stretch"):
                X.update_experiment(exp["experiment_id"], status="paused")
                st.rerun()
            if d.button("⏹️ Stop", width="stretch"):
                X.update_experiment(exp["experiment_id"], status="finished")
                st.rerun()
    else:
        st.caption(f"No experiment running: new chats use **{pname(X.settings()['default_pattern'])}**.")

    if edit:
        with st.expander("➕ Start a new experiment", expanded=not exp):
            with st.form("new-ab"):
                c1, c2 = st.columns(2)
                control = c1.selectbox("A · control", patterns.ORDER, format_func=pname)
                treatment = c2.selectbox("B · treatment", patterns.ORDER, index=1, format_func=pname)
                alloc = st.radio("Traffic", ["canary", "fixed", "bandit"], horizontal=True, captions=[
                    "start small, ramp 1→5→10→25→50→100%", "a fixed split", "Thompson sampling moves traffic to the winner"])
                c3, c4, c5 = st.columns(3)
                pct = c3.select_slider("Start with % to B", [1, 5, 10, 25, 50], value=10)
                metric = c4.selectbox("Primary metric", ["passed", "quality≥0.8"],
                                      help="passed = the critic and the code verifier passed the answer")
                n_min = c5.number_input("Min turns per arm", 5, 1000, 30)
                c6, c7 = st.columns(2)
                rb = c6.toggle("Auto-rollback", True, help="Cut B to 0% when its quality is significantly lower")
                drop = c7.slider("Rollback when B's quality drops by", 0.05, 0.5, 0.15, 0.05)
                name = st.text_input("Name", f"{pname(control)} vs {pname(treatment)}")
                if st.form_submit_button("🚀 Start", type="primary"):
                    try:
                        X.create_experiment(name, control, treatment, pct, alloc, "passed" if metric == "passed" else "quality",
                                            int(n_min), rb, drop)
                        st.toast("Experiment started: new chat sessions are assigned A or B.")
                        st.rerun()
                    except ValueError as exc:
                        st.error(str(exc))

    exps = X.experiments_list()
    if not exps:
        st.info("No experiments yet. Start one above, then chat (each new chat session is assigned an arm), or simulate traffic.")
        return
    labels = [f"{e['experiment_id']} · {e['name']} · {e['status']}" + (" · published" if e["source"] == "published" else "")
              for e in exps]
    e = exps[labels.index(st.selectbox("Experiment", labels))]
    res = X.analyse(e["experiment_id"])
    arms, prop = res["arms"], res["proportion"]
    color = {"ship B": "success", "lean B": "info", "roll back B": "error"}.get(res["recommendation"], "warning")
    getattr(st, color)(f"**Recommendation: {res['recommendation']}** · " + " · ".join(res["why"]))

    cols = st.columns(2)
    for col, arm, pid in ((cols[0], "A", e["control"]), (cols[1], "B", e["treatment"])):
        a = arms[arm]
        with col, st.container(border=True):
            st.markdown(f"**{arm} · {pname(pid)}**")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Turns", a["n"], help=f"{a['sessions']} sessions")
            m2.metric("Pass rate", f"{a['successes'] / a['n']:.0%}" if a["n"] else "-")
            q = [x for x in a["quality"] if x is not None]
            m3.metric("Quality", f"{sum(q) / len(q):.2f}" if q else "-")
            lat = [x for x in a["latency"] if x is not None]
            m4.metric("Latency", f"{sum(lat) / len(lat):.1f}s" if lat else "-")
            cost = [x or 0 for x in a["cost"]]
            th = a["thumbs"]
            st.caption(f"${(sum(cost) / len(cost) if cost else 0) * 1000:.2f} per 1k turns · "
                       f"{(sum(c or 0 for c in a['calls']) / len(a['calls'])) if a['calls'] else 0:.1f} calls/turn · "
                       f"thumbs up {sum(th)}/{len(th)}" if a["n"] else "no data yet")

    rows = []
    if prop.get("ok"):
        rows.append({"metric": "pass rate", "A": f"{prop['a']:.1%}", "B": f"{prop['b']:.1%}", "B - A": f"{prop['diff']:+.1%}",
                     "95% CI": f"[{prop['ci'][0]:+.1%}, {prop['ci'][1]:+.1%}]", "p": _fmt_p(prop["p"]),
                     "test": "two-proportion z", "P(B better)": f"{prop['p_b_better']:.0%}",
                     "expected loss of B": f"{prop['expected_loss_b']:.2%}"})
    for key, label, fmt in (("quality", "quality", "{:+.3f}"), ("latency", "latency (s)", "{:+.2f}"), ("cost", "cost ($/turn)", "{:+.6f}")):
        w = res[key]
        if w.get("ok"):
            rows.append({"metric": label, "A": f"{w['a']:.3f}", "B": f"{w['b']:.3f}", "B - A": fmt.format(w["diff"]),
                         "95% CI": f"[{fmt.format(w['ci'][0])}, {fmt.format(w['ci'][1])}]", "p": _fmt_p(w["p"]),
                         "test": f"Welch t (df {w['df']:.0f}); bootstrap [{fmt.format(w['boot_ci'][0])}, {fmt.format(w['boot_ci'][1])}]",
                         "P(B better)": "", "expected loss of B": f"Cohen's d {w['effect_d']:+.2f}"})
    if rows:
        st.markdown("##### Statistical analysis")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    s, asg = res["srm"], res["assignments"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Sessions assigned", f"A {asg.get('A', 0)} · B {asg.get('B', 0)}")
    c2.metric("Sample-ratio check", f"p = {_fmt_p(s['p'])}" if s.get("ok") else "needs 20+",
              help="Chi-square of the observed split against the configured one. p < 0.01 means the assignment is broken.")
    c3.metric("Turns needed for ±10 pts", f"{res['sample_size_10pt']:,}",
              help="Total turns to detect a 10-point change in the pass rate at α=0.05, power 0.8, at this split.")
    with st.expander("🔢 Power calculator"):
        p1, p2, p3 = st.columns(3)
        base = p1.slider("Baseline pass rate", 0.05, 0.95, float(prop["a"]) if prop.get("ok") and 0.05 < prop["a"] < 0.95 else 0.7, 0.01)
        mde = p2.slider("Smallest change worth detecting", 0.01, 0.3, 0.05, 0.01)
        split = p3.slider("% to B", 1, 99, int(e["traffic_pct"]) or 50)
        st.metric("Turns needed in total", f"{X.sample_size(base, mde, share_b=split / 100):,}")
        st.caption("With a canary at 5% you need far more traffic than at 50%: ramp once the guardrail looks safe.")

    runs = X.runs(roles=("primary", "ab"), experiment_id=e["experiment_id"])
    if runs:
        df = pd.DataFrame(runs)
        df["t"] = pd.to_datetime(df["created_at"])
        df = df.sort_values("t")
        df["n"] = df.groupby("arm").cumcount() + 1
        df["cum pass rate"] = df.groupby("arm")["passed"].cumsum() / df["n"]
        df["arm label"] = df["arm"].map({"A": f"A · {pname(e['control'])}", "B": f"B · {pname(e['treatment'])}"})
        c1, c2 = st.columns(2)
        c1.altair_chart(alt.Chart(df).mark_line(point=True).encode(
            x=alt.X("n:Q", title="turns in arm"), y=alt.Y("cum pass rate:Q", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("arm label:N", title=None, legend=alt.Legend(orient="bottom"))).properties(
            title="Cumulative pass rate", height=260), width="stretch")
        c2.altair_chart(alt.Chart(df.dropna(subset=["quality"])).mark_boxplot(extent="min-max").encode(
            x=alt.X("arm label:N", title=None), y=alt.Y("quality:Q", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("arm label:N", legend=None)).properties(title="Quality per turn", height=260), width="stretch")
        c3, c4 = st.columns(2)
        c3.altair_chart(alt.Chart(df).mark_bar(opacity=.75).encode(
            x=alt.X("latency_s:Q", bin=alt.Bin(maxbins=20), title="latency (s)"), y=alt.Y("count()", stack=None),
            color=alt.Color("arm label:N", legend=None)).properties(title="Latency", height=220), width="stretch")
        ramp = pd.DataFrame(e["ramp"])
        if not ramp.empty:
            ramp["at"] = pd.to_datetime(ramp["at"])
            c4.altair_chart(alt.Chart(ramp).mark_line(interpolate="step-after", point=True, color="#EA580C").encode(
                x=alt.X("at:T", title=None), y=alt.Y("pct:Q", title="% to B"), tooltip=["at:T", "pct:Q", "why:N"]).properties(
                title="Traffic to B over time (canary ramp, rollbacks)", height=220), width="stretch")
        with st.expander(f"All {len(df)} turns in this experiment"):
            st.dataframe(df[["created_at", "arm", "pattern", "intent", "decision", "passed", "quality", "latency_s", "llm_calls",
                             "cost_usd", "query", "reply"]], hide_index=True, width="stretch")

    if edit and e["status"] == "running" and llm.mode() != "none":
        with st.expander("🎲 Simulate traffic (uses the model)"):
            st.caption("New sessions, each assigned by this experiment, each asking one golden question from the scenario "
                       "catalogue. Tickets they would open go to a sandbox, not the Support desk.")
            n = st.slider("Sessions", 2, 60, 10)
            if st.button(f"Run {n} simulated sessions", type="primary"):
                from kartify import traffic
                bar_ = st.progress(0.0)
                log = st.empty()
                lines = []

                def done(i, row):
                    lines.append(f"{'✅' if row['passed'] else '❌'} arm {row['arm']} · {pname(row['pattern'])} · {row['case']} · "
                                 f"{row['outcome']} · {row['seconds']:.0f}s")
                    bar_.progress((i + 1) / n, text=f"{i + 1}/{n}")
                    log.markdown("\n".join(f"- {x}" for x in lines[-8:]))
                traffic.simulate_ab(n, on_done=done)
                st.success("Done. The analysis above now includes these sessions.")
                time.sleep(0.5)
                st.rerun()


# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Shadow testing
# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
def _pairs(role: str = "shadow") -> pd.DataFrame:
    rows = X.runs()
    prim = {(r["session_id"], r["turn_index"]): r for r in rows if r["role"] in ("primary", "ab")}
    out = []
    for r in rows:
        p = prim.get((r["session_id"], r["turn_index"]))
        if r["role"] != role or not p or r["error"] or r["quality"] is None or p["quality"] is None:
            continue
        d = r["quality"] - p["quality"]
        out.append({"session": r["session_id"], "turn": r["turn_index"], "query": r["query"], "primary": p["pattern"],
                    "shadow": r["pattern"], "Δ quality": round(d, 3), "result": "win" if d > 0.02 else ("loss" if d < -0.02 else "tie"),
                    "Δ latency s": round((r["latency_s"] or 0) - (p["latency_s"] or 0), 2),
                    "Δ cost $/1k": round(((r["cost_usd"] or 0) - (p["cost_usd"] or 0)) * 1000, 3),
                    "similarity": round(similarity(p["reply"], r["reply"]), 2),
                    "flips pass": bool(r["passed"]) != bool(p["passed"]), "created_at": r["created_at"],
                    "_p": p, "_s": r})
    return pd.DataFrame(out)


def shadow_tab(edit: bool):
    stt = X.settings()
    st.caption("A shadow test runs other patterns on real chat turns AFTER the customer has the answer, on the same evidence, "
               "with no side effects. You see how a candidate would have answered real traffic before giving it any.")
    c1, c2, c3 = st.columns([1, 3, 1])
    on = c1.toggle("Shadow on", stt["shadow_enabled"], disabled=not edit)
    pats = c2.multiselect("Shadow patterns", patterns.ORDER, default=stt["shadow_patterns"], format_func=pname, disabled=not edit)
    pct = c3.number_input("Sample %", 1, 100, int(stt["shadow_sample_pct"]), disabled=not edit)
    if edit and st.button("💾 Save shadow settings"):
        X.save_settings(shadow_enabled=on, shadow_patterns=pats, shadow_sample_pct=int(pct))
        st.toast("Saved. Shadow runs start with the next chat answer.")
        st.rerun()
    df = _pairs("shadow")
    src = "shadow"
    if df.empty:
        df, src = _pairs("compare"), "compare"
        if df.empty:
            st.info("No shadow results yet. Turn shadow on and chat, or compare workflows in a chat.")
            return
        st.caption("No shadow runs yet, so this shows the in-chat comparisons (same evidence, same grading).")
    agg = df.groupby("shadow").agg(turns=("result", "size"), wins=("result", lambda x: (x == "win").sum()),
                                   ties=("result", lambda x: (x == "tie").sum()), losses=("result", lambda x: (x == "loss").sum()),
                                   mean_dq=("Δ quality", "mean"), mean_dlat=("Δ latency s", "mean"),
                                   mean_dcost=("Δ cost $/1k", "mean"), similarity=("similarity", "mean"),
                                   flips=("flips pass", "sum")).reset_index()
    agg["shadow"] = agg["shadow"].map(pname)
    st.markdown(f"##### {('Shadow' if src == 'shadow' else 'Comparison')} results vs the answer the customer got")
    st.dataframe(agg, hide_index=True, width="stretch", column_config={
        "mean_dq": st.column_config.NumberColumn("mean Δ quality", format="%+.3f"),
        "mean_dlat": st.column_config.NumberColumn("mean Δ latency (s)", format="%+.1f"),
        "mean_dcost": st.column_config.NumberColumn("mean Δ $/1k turns", format="%+.2f"),
        "similarity": st.column_config.ProgressColumn("similarity", min_value=0, max_value=1),
        "flips": st.column_config.NumberColumn("pass/fail flips")})
    wl = df.groupby(["shadow", "result"]).size().reset_index(name="n")
    wl["shadow"] = wl["shadow"].map(pname)
    st.altair_chart(alt.Chart(wl).mark_bar().encode(
        y=alt.Y("shadow:N", title=None), x=alt.X("n:Q", stack="normalize", title="share of turns"),
        color=alt.Color("result:N", scale=alt.Scale(domain=["win", "tie", "loss"], range=["#0B8A6F", "#94A3B8", "#B4322A"]))
    ).properties(height=40 + 28 * len(agg), title="Win / tie / loss by quality (tie = within 0.02)"), width="stretch")

    st.markdown("##### Turn by turn")
    df = df.sort_values("created_at", ascending=False)
    labels = [f"{r['created_at'][:16].replace('T', ' ')} · {pname(r['shadow'])} vs {pname(r['primary'])} · {r['result']} "
              f"({r['Δ quality']:+.2f}) · {r['query'][:60]}" for _, r in df.iterrows()]
    i = labels.index(st.selectbox("Pick a turn", labels))
    row = df.iloc[i]
    c1, c2 = st.columns(2)
    with c1:
        card(row["_p"])
    with c2:
        card(row["_s"], row["_p"]["reply"])
    st.markdown("**Word diff** (red: only in the customer's answer · green: only in the shadow's)")
    st.markdown(f'<div class="k-card">{diff_html(row["_p"]["reply"], row["_s"]["reply"])}</div>', unsafe_allow_html=True)
    data = history.load(row["session"])
    if edit and data and llm.mode() != "none" and row["turn"] < len(data["turn_rows"]):
        if st.button("🤖 Ask the LLM judge which is better (both orders, to cancel position bias)"):
            from kartify import traffic
            t = data["turn_rows"][int(row["turn"])]
            v = traffic.pairwise_judge(t["query"], t["result"]["evidence"], row["_p"]["reply"], row["_s"]["reply"])
            if v["winner"] != "tie":
                win, lose = (row["primary"], row["shadow"]) if v["winner"] == "A" else (row["shadow"], row["primary"])
                X.prefer(row["session"], int(row["turn"]), win, [lose], judge="llm", reason=v["reason"])
            st.info(f"Judge: **{ {'A': pname(row['primary']), 'B': pname(row['shadow']), 'tie': 'tie'}[v['winner']] }** — {v['reason']}")


# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Compare & evaluate
# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
def _pareto(df: pd.DataFrame, better_high: str, better_low: str) -> list[str]:
    keep = []
    for _, r in df.iterrows():
        dominated = any((o[better_high] >= r[better_high] and o[better_low] <= r[better_low]) and
                        (o[better_high] > r[better_high] or o[better_low] < r[better_low]) for _, o in df.iterrows())
        if not dominated:
            keep.append(r["pattern"])
    return keep


def compare_tab(edit: bool):
    c1, c2 = st.columns([1, 3])
    pub = c1.toggle("Include published data", True, help="Results run locally and committed to experiments/published/")
    roles = c2.multiselect("Runs", list(ROLES), default=list(ROLES), format_func=lambda r: ROLES[r])
    board = pd.DataFrame(X.leaderboard(pub, tuple(roles) or None))
    if board.empty:
        st.info("No workflow runs yet. Chat with comparisons on, simulate A/B traffic, or run an offline comparison below.")
    else:
        board = board.sort_values(["pass_rate", "quality"], ascending=False)
        front = _pareto(board.dropna(subset=["quality"]), "quality", "cost_per_turn")
        board["Pareto"] = board["pattern"].isin(front).map({True: "★", False: ""})
        board["cost_1k"] = board["cost_per_turn"] * 1000
        show = board.assign(pattern=board["pattern"].map(pname))
        st.markdown("##### Leaderboard")
        st.dataframe(show[["pattern", "Pareto", "runs", "pass_rate", "quality", "latency_p50", "latency_p95", "llm_calls", "tokens",
                           "cost_1k", "errors"]], hide_index=True, width="stretch", column_config={
            "pass_rate": st.column_config.ProgressColumn("pass rate", min_value=0, max_value=1, format="percent"),
            "quality": st.column_config.ProgressColumn("quality", min_value=0, max_value=1, format="%.2f"),
            "latency_p50": st.column_config.NumberColumn("p50 s", format="%.1f"),
            "latency_p95": st.column_config.NumberColumn("p95 s", format="%.1f"),
            "llm_calls": st.column_config.NumberColumn("calls", format="%.1f"),
            "tokens": st.column_config.NumberColumn("tokens", format="%.0f"),
            "cost_1k": st.column_config.NumberColumn("$ / 1k turns", format="%.2f")})
        st.caption("★ = on the Pareto front of quality vs cost: no other pattern is both better and cheaper.")
        c1, c2 = st.columns(2)
        c1.altair_chart(alt.Chart(board.dropna(subset=["quality"])).mark_circle(opacity=.85, stroke="#0F172A").encode(
            x=alt.X("cost_1k:Q", title="$ per 1k turns"), y=alt.Y("quality:Q", scale=alt.Scale(zero=False)),
            size=alt.Size("latency_p50:Q", title="p50 s", scale=alt.Scale(range=[80, 900])),
            color=alt.Color("pattern:N", scale=COLOR, legend=None), tooltip=["pattern", "runs", "pass_rate", "quality",
                                                                             "latency_p50", "cost_1k"]
        ).properties(title="Quality vs cost (size = latency)", height=320), width="stretch")
        runs = pd.DataFrame([r for r in X.runs(include_published=pub, roles=tuple(roles) or None) if r["intent"] and not r["error"]])
        if not runs.empty:
            heat = runs.groupby(["intent", "pattern"]).agg(pass_rate=("passed", "mean"), n=("passed", "size")).reset_index()
            c2.altair_chart(alt.Chart(heat).mark_rect().encode(
                x=alt.X("pattern:N", title=None, sort=patterns.ORDER), y=alt.Y("intent:N", title=None),
                color=alt.Color("pass_rate:Q", scale=alt.Scale(scheme="redyellowgreen", domain=[0, 1])),
                tooltip=["intent", "pattern", "pass_rate", "n"]).properties(title="Pass rate by intent", height=320), width="stretch")
    elo = X.elo(pub)
    if elo:
        st.markdown("##### Preference ratings (Elo)")
        st.caption("From '👍 This one is best' clicks in chat comparisons and LLM pairwise judgements on the Shadow tab.")
        st.dataframe(pd.DataFrame([{**r, "pattern": pname(r["pattern"])} for r in elo]), hide_index=True, width="stretch")

    if edit and llm.mode() != "none":
        with st.expander("🧪 Run an offline comparison (uses the model)"):
            from kartify import traffic
            cs = traffic.cases()
            pats = st.multiselect("Patterns", patterns.ORDER, default=["critique_loop", "single_pass", "expert_ensemble"],
                                  format_func=pname, key="off-pats")
            pick = st.multiselect("Golden questions", [c["id"] for c in cs], default=[c["id"] for c in cs[:3]],
                                  format_func=lambda i: next(f"{c['title']} · “{c['question'][:50]}”" for c in cs if c["id"] == i))
            if st.button(f"Run {len(pats)} patterns × {len(pick)} questions", type="primary", disabled=not (pats and pick)):
                with st.status("Preparing evidence packs…", expanded=True) as box:
                    prepared = traffic.prepare(pick, on_done=lambda c, ok: box.write(f"{'✅' if ok else '⏭️'} {c['title']}"))
                    box.update(label=f"Running {len(pats) * len(prepared)} pattern runs…")
                    traffic.compare_offline(pats, prepared, on_done=lambda pid, c, out: box.write(
                        f"{'✅' if out['crit'].get('passed') else '❌'} {pname(pid)} · {c['title']} · {out['latency_s']:.0f}s"))
                    box.update(label="Done", state="complete")
                st.rerun()


# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Optuna
# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
def optuna_tab(edit: bool):
    from kartify import optuna_lab as O
    if not O.available():
        st.warning("Optuna is not installed: `pip install optuna`.")
        return
    added = O.sync_workflow_trials()
    if C.OPTUNA_DASHBOARD == "on":
        st.link_button("🎯 Open the Optuna Dashboard", "/optuna/dashboard", type="primary")
    else:
        st.caption("The Optuna Dashboard is off on this deployment (it needs ~110 MB more than Render's free 512 MB). "
                   "Run locally, or set KARTIFY_OPTUNA_DASHBOARD=on on a bigger instance. The charts below use the same studies.")
    st.markdown(f"##### Study `{O.WORKFLOWS}` · every workflow run is a trial" + (f" (+{added} new)" if added else ""))
    st.caption("Three objectives: quality ↑, latency ↓, cost ↓. Trials on the Pareto front are the runs no other run beats on "
               "all three. Per pattern, the share of its runs on the front shows which patterns earn their cost.")
    wf = O.trials_frame(O.WORKFLOWS)
    if wf.empty or "quality" not in wf:
        st.info("No trials yet: chat, compare or simulate traffic first.")
    else:
        front = set(O.pareto(O.WORKFLOWS))
        wf["Pareto"] = wf["trial"].isin(front)
        c1, c2 = st.columns([3, 2])
        c1.altair_chart(alt.Chart(wf).mark_point(filled=True).encode(
            x=alt.X("latency_s:Q", title="latency (s)"), y=alt.Y("quality:Q", scale=alt.Scale(zero=False)),
            color=alt.Color("param_pattern:N", scale=COLOR, title="pattern"),
            shape=alt.Shape("Pareto:N", scale=alt.Scale(domain=[True, False], range=["diamond", "circle"])),
            size=alt.condition("datum.Pareto", alt.value(160), alt.value(40)),
            tooltip=["trial", "param_pattern", "quality", "latency_s", "cost_usd", "attr_role", "attr_intent"]
        ).properties(title="Pareto front: quality vs latency (◆ = on the 3-objective front)", height=340), width="stretch")
        share = wf.groupby("param_pattern").agg(trials=("trial", "size"), on_front=("Pareto", "sum")).reset_index()
        share["share on front"] = share["on_front"] / share["trials"]
        share["pattern"] = share["param_pattern"].map(pname)
        c2.dataframe(share[["pattern", "trials", "on_front", "share on front"]].sort_values("share on front", ascending=False),
                     hide_index=True, width="stretch", column_config={"share on front": st.column_config.ProgressColumn(
                         min_value=0, max_value=1, format="percent")})

    tuning = O.latest_tuning()
    st.markdown(f"##### Study `{tuning}` · TPE search over pattern + settings")
    st.caption(f"Utility per golden question = quality - {O.COST_WEIGHT} × cents per turn - {O.LATENCY_WEIGHT} × (seconds / 10). "
               "Each question is a pruning step: the median pruner stops trials that fall behind early.")
    tu = O.trials_frame(tuning)
    if tu.empty:
        st.info("No tuning trials yet." + (" Run some below." if edit else " Run them locally: scripts/publish_results.sh."))
    else:
        done = tu[tu["state"] == "COMPLETE"].copy()
        if not done.empty:
            done["best so far"] = done["value"].cummax()
            c1, c2 = st.columns([3, 2])
            base = alt.Chart(done).encode(x=alt.X("trial:Q"))
            c1.altair_chart((base.mark_circle(size=70).encode(y=alt.Y("value:Q", title="utility"),
                                                             color=alt.Color("param_pattern:N", scale=COLOR, title="pattern"),
                                                             tooltip=[c for c in done.columns if c.startswith(("param_", "attr_")) or c in ("trial", "value")])
                             + base.mark_line(color="#0F172A", interpolate="step-after").encode(y="best so far:Q"))
                            .properties(title="Optimization history", height=300), width="stretch")
            imp = O.importances(tuning)
            if imp:
                c2.altair_chart(alt.Chart(pd.DataFrame({"param": list(imp), "importance": list(imp.values())})).mark_bar(
                    color="#7C3AED").encode(x="importance:Q", y=alt.Y("param:N", sort="-x", title=None)).properties(
                    title="Parameter importance (η²: share of utility variance)", height=300), width="stretch")
            best = done.loc[done["value"].idxmax()]
            bp = {k[6:]: best[k] for k in done.columns if k.startswith("param_") and pd.notna(best[k])}
            st.success(f"Best: trial {int(best['trial'])} · utility {best['value']:.3f} · " + ", ".join(f"{k}={v}" for k, v in bp.items()))
            if edit and st.button("✅ Make the best trial the default workflow"):
                pid = bp.pop("pattern")
                params = dict(X.settings()["pattern_params"])
                if bp:
                    params[pid] = {**X.params_for(pid), **{k: int(v) for k, v in bp.items()}}
                X.save_settings(default_pattern=pid, pattern_params=params)
                st.toast(f"New chats now use {pname(pid)}" + (f" with {bp}" if bp else ""))
        pruned = (tu["state"] == "PRUNED").sum()
        st.caption(f"{len(tu)} trials · {len(done)} complete · {pruned} pruned")
        with st.expander("All tuning trials"):
            st.dataframe(tu.drop(columns=["intermediate"]), hide_index=True, width="stretch")

    if edit and llm.mode() != "none":
        with st.expander("▶️ Run tuning trials (uses the model)"):
            from kartify import traffic
            cs = traffic.cases()
            pats = st.multiselect("Patterns to search", patterns.ORDER,
                                  default=["critique_loop", "single_pass", "self_consistency", "graph_of_thoughts"],
                                  format_func=pname, key="tune-pats")
            pick = st.multiselect("Golden questions", [c["id"] for c in cs], default=[c["id"] for c in cs[:3]], key="tune-cases",
                                  format_func=lambda i: next(c["title"] for c in cs if c["id"] == i))
            n = st.slider("Trials", 2, 30, 8)
            if st.button(f"Run {n} trials", type="primary", disabled=not (pats and pick)):
                with st.status("Preparing evidence packs…", expanded=True) as box:
                    prepared = traffic.prepare(pick)
                    box.update(label=f"Tuning on {len(prepared)} questions…")
                    best = O.tune(n, pats, prepared, on_trial=lambda t: box.write(
                        f"trial {t.number}: {t.state.name} · {t.params} · " + (f"utility {t.value:.3f}" if t.value is not None else "")))
                    box.update(label=f"Done. Best: {best}", state="complete")
                st.rerun()
