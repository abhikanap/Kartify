"""🧪 Scenario simulator (LangWatch Scenario): run simulated customers against the agent, watch the conversations live,
and read the judge's verdict per criterion plus our deterministic expectations."""
from __future__ import annotations

import asyncio
import queue
import threading
import time

import pandas as pd
import streamlit as st

from kartify import llm, tracking
from scenarios.catalog import CATEGORIES, SCENARIOS
from ui.common import chip, esc, page_header, sidebar_status

STAGES = {1: "Problem framing", 2: "See & do", 3: "Think & act", 4: "Evaluation", 5: "Safety & guardrails",
          6: "Deployment", 7: "Monitoring", 8: "Continuous improvement"}


def _links(suite: dict) -> dict:
    """Original session run id -> run id in THIS MLflow. Published suites come from another machine's MLflow, so their
    runs are loaded here in the background the first time the suite is opened (scenarios/seed.py)."""
    if not tracking.enabled():
        return {}
    from scenarios import seed
    key = f"links-{suite['suite_id']}"
    cached = st.session_state.get(key)
    if cached and cached["complete"]:
        return cached["map"]
    try:
        m = seed.run_ids(suite)
    except Exception:
        return {}
    missing = [r for r in suite["rows"] if r.get("session_run_id") and r["session_run_id"] not in m]
    if missing:
        seed.seed_in_background(suite)
    st.session_state[key] = {"map": m, "complete": not missing}
    return m


def _render_result(r: dict, links: dict | None = None):
    ok = r["passed"]
    stage = f"stage {r['stage']} · {STAGES[r['stage']]}"
    cost = f"{r['seconds']:.0f}s · {r['llm_calls']} calls"
    st.markdown(f'<div class="k-card"><h4>{"✅" if ok else "❌"} {esc(r["title"])}</h4>'
                f'{chip(r["category"])}{chip(r["mode"], "blue")}{chip(stage, "violet")}'
                f'{chip(r["customer"] + " · " + r["order"], "green")}{chip(cost)}</div>', unsafe_allow_html=True)
    c1, c2 = st.columns([3, 2])
    with c1:
        for t in r["transcript"]:
            st.markdown(f'<div class="k-bubble-u">🧑 {esc(t["user"])}</div><div class="k-bubble-a">🛒 {esc(t["assistant"])}</div>',
                        unsafe_allow_html=True)
    with c2:
        st.markdown("**Judge (LLM)**")
        for c in r["criteria_passed"]:
            st.markdown(f"✅ {c}")
        for c in r["criteria_failed"]:
            st.markdown(f"❌ {c}")
        st.markdown("**Expectations (code)**")
        if r["expectation_failures"]:
            for f in r["expectation_failures"]:
                st.markdown(f"❌ {f}")
        else:
            st.markdown("✅ outcome, decision and records as expected")
        if r.get("error"):
            st.error(r["error"])
        if r.get("judge_reasoning"):
            with st.popover("Judge's reasoning"):
                st.write(r["judge_reasoning"])
        rid = (links or {}).get(r.get("session_run_id") or "") if links is not None else r.get("session_run_id")
        if rid and tracking.enabled():
            st.markdown(f"[Agent session in MLflow]({tracking.ui_url('#/experiments/' + str(tracking.experiment_id()) + '/runs/' + rid)})")
        elif r.get("session_run_id") and tracking.enabled():
            st.caption("⏳ Loading this session into MLflow… (published suites are copied into this deployment's MLflow)")
        elif r.get("session_run_id"):
            st.caption("MLflow is off here: the turn details below come from the suite file.")
    if r.get("turn_records"):
        from ui.chat import render_explain
        for i, rec in enumerate(r["turn_records"]):
            render_explain(rec, {}, f"sim-{r['id']}-{rec.get('run_id', i)}")


def page():
    from scenarios import results        # light; scenarios.runner (LangWatch + litellm, ~330 MB) loads only on Run
    page_header("Scenario Simulator", "LangWatch Scenario · simulated customers · LLM judge + code expectations")
    sidebar_status()
    mode = llm.mode()
    tab_run, tab_hist, tab_cat = st.tabs(["▶️ Run", "📚 Results history", "🗂️ Catalogue"])

    with tab_cat:
        st.dataframe(pd.DataFrame([{"id": s.id, "title": s.title, "category": s.category, "mode": s.mode, "stage": s.stage,
                                    "customer": s.customer, "order": s.order, "criteria": len(s.criteria),
                                    "turns": " ⏎ ".join(s.turns) if s.turns else f"simulated · max {s.max_turns} turns",
                                    "expect": str(s.expect)} for s in SCENARIOS]), hide_index=True, width="stretch")
        st.caption("Scripted scenarios replay exact customer messages (regressions). Simulated scenarios let an LLM play the "
                   "customer from a persona. Every scenario is graded twice: by the LLM judge on its criteria, and by code on "
                   "what the agent actually did (decision, records created, model calls).")

    with tab_hist:
        suites = results.latest_suites(15)
        if not suites:
            st.caption("No suites yet. Run some scenarios.")
        else:
            st.line_chart(pd.DataFrame([{"suite": s["suite_id"][:15], "pass rate": s["pass_rate"]} for s in reversed(suites)]).set_index("suite"))
            labels = [f"{x['suite_id']} · {x['passed']}/{x['n']} passed · {x['simulator_via']}" + (" · published" if x.get("published") else "")
                      for x in suites]
            s = suites[labels.index(st.selectbox("Suite", labels))]
            a, b, c, d = st.columns(4)
            a.metric("Pass rate", f"{s['pass_rate']:.0%}"); b.metric("Judge passed", f"{s['judge_passed']}/{s['n']}")
            c.metric("Expectations passed", f"{s['expectations_passed']}/{s['n']}"); d.metric("Suite time", f"{s['seconds']:.0f}s")
            links = _links(s)
            if tracking.enabled() and s.get("published"):
                from scenarios import seed
                stt = seed.status(s["suite_id"])
                if stt and stt["done"] < stt["total"] and not stt["error"]:
                    st.info(f"⏳ Copying this published suite into this deployment's MLflow: {stt['done']}/{stt['total']} "
                            "sessions. Links appear as each one lands.")
                    st.button("Refresh", key=f"seed-refresh-{s['suite_id']}")
                elif stt and stt["error"]:
                    st.warning(f"Could not copy the suite into MLflow: {stt['error']}")
            elif s.get("mlflow_run_id"):
                st.caption(f"MLflow run `{s['mlflow_run_id']}` in experiment kartify-scenarios")
            for r in s["rows"]:
                with st.expander(f"{'✅' if r['passed'] else '❌'} {r['title']} · {r['category']}"):
                    _render_result(r, links)

    with tab_run:
        if mode == "none":
            st.error("No model access configured, so scenarios cannot run here. Results history still works.")
            return
        if not results.runs_enabled():
            st.info("Running simulations is switched off on this deployment (KARTIFY_SIMULATOR_RUNS=off): LangWatch Scenario "
                    "and litellm need about 330 MB more memory than a Render free instance has. Run them locally and publish "
                    "them with `scripts/publish_results.sh`: the **Results history** tab shows the published runs, and their "
                    "agent sessions are copied into this deployment's MLflow, so the links work here too.")
            return
        st.caption(f"Agent: **{mode}** mode · simulator + judge via **{results.describe_route()}**")
        cats = st.multiselect("Categories", CATEGORIES, default=CATEGORIES)
        options = [s for s in SCENARIOS if s.category in cats]
        chosen = st.multiselect("Scenarios", [s.id for s in options], default=[s.id for s in options],
                                format_func=lambda i: next(f"{s.title} ({s.mode})" for s in SCENARIOS if s.id == i))
        conc = st.slider("Run in parallel", 1, 4, 3, help="Each scenario is its own customer session; 3 is a good balance.")
        if not st.button(f"▶️ Run {len(chosen)} scenario(s)", type="primary", disabled=not chosen):
            return

        from scenarios import runner
        events: queue.Queue = queue.Queue()
        holder: dict = {}

        def work():
            try:
                holder["summary"] = asyncio.run(runner.run_suite(
                    chosen, conc, on_turn=lambda sid, q, tr: events.put(("turn", sid, q, tr.final_response, tr.outcome)),
                    on_done=lambda r: events.put(("done", r["id"], r)), label="ui"))
            except Exception as exc:
                holder["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                events.put(("end",))

        threading.Thread(target=work, daemon=True).start()
        progress = st.progress(0.0, text="Starting simulations…")
        boxes = {sid: st.empty() for sid in chosen}
        convo = {sid: [] for sid in chosen}
        results = {}
        t0 = time.time()

        def draw(sid):
            spec = next(s for s in SCENARIOS if s.id == sid)
            r = results.get(sid)
            state = "⏳ running" if convo[sid] and not r else ("✅ passed" if r and r["passed"] else ("❌ failed" if r else "· queued"))
            bubbles = "".join(f'<div class="k-bubble-u">🧑 {esc(u)}</div><div class="k-bubble-a">🛒 {esc(a)} '
                              f'<span class="k-muted">[{esc(o)}]</span></div>' for u, a, o in convo[sid][-3:])
            boxes[sid].markdown(f'<div class="k-card"><h4>{state} · {esc(spec.title)}</h4>{chip(spec.category)}'
                                f'{chip(spec.mode, "blue")}{bubbles}</div>', unsafe_allow_html=True)

        for sid in chosen:
            draw(sid)
        while True:
            try:
                ev = events.get(timeout=0.5)
            except queue.Empty:
                progress.progress(len(results) / len(chosen), text=f"{len(results)}/{len(chosen)} done · {time.time() - t0:.0f}s")
                continue
            if ev[0] == "end":
                break
            if ev[0] == "turn":
                convo[ev[1]].append((ev[2], ev[3], ev[4]))
                draw(ev[1])
            elif ev[0] == "done":
                results[ev[1]] = ev[2]
                draw(ev[1])
            progress.progress(len(results) / len(chosen), text=f"{len(results)}/{len(chosen)} done · {time.time() - t0:.0f}s")
        if "error" in holder:
            st.error(holder["error"])
            return
        s = holder["summary"]
        st.success(f"{s['passed']}/{s['n']} passed ({s['pass_rate']:.0%}) in {s['seconds']:.0f}s - saved to Results history"
                   + (" and MLflow (kartify-scenarios)" if s.get("mlflow_run_id") else ""))
        for sid in chosen:
            boxes[sid].empty()
        for r in s["rows"]:
            with st.expander(f"{'✅' if r['passed'] else '❌'} {r['title']}", expanded=not r["passed"]):
                _render_result(r)                    # a fresh run: its session runs are in this MLflow
