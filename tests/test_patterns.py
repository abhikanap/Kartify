"""Workflow patterns, chat history, A/B and shadow testing, statistics. Offline: a fake model answers every schema."""
from __future__ import annotations

import os

os.environ["MLFLOW_TRACKING_URI"] = ""
os.environ.setdefault("KARTIFY_OPS_DB", "/tmp/kartify-test-ops.db")
os.environ.setdefault("KARTIFY_RUNS_DIR", "/tmp/kartify-test-runs")

import pytest  # noqa: E402

from kartify import agents as A, config as C, experiments as X, graph as G, history as H, patterns as PT, store  # noqa: E402
from kartify.llm import LLMCall  # noqa: E402

GOOD = "A return is possible; refund $27.02 to your original payment method. Should I raise it?"


class SchemaLLM:
    """Answers by schema name. `fail_first` makes the critic reject the first n drafts."""

    def __init__(self, fail_first: int = 0):
        self.fail_first, self.calls, self.graded = fail_first, [], 0

    def call(self, role, node, purpose, prompt, schema=None, schema_name="", sink=None, run_id="-", user_text=None):
        self.calls.append(node)
        n = schema_name
        if node == "router":
            out = {"intent": "return_request", "reason": "change_of_mind", "item_opened": "no", "wants": "refund",
                   "sentiment": "calm", "confidence": 0.9, "rationale": "t"}
        elif n == "critic":
            self.graded += 1
            ok = self.graded > self.fail_first
            out = {"claims": [{"claim": "x", "evidence_ids": ["D1"], "supported": ok}], "groundedness": 1.0 if ok else 0.4,
                   "precision": 1.0, "completeness": 1.0, "policy_ok": ok, "issues": [] if ok else ["fix it"]}
        elif n == "guard":
            out = {"response_safety": "SAFE", "conversation_health": "SAFE", "reason": "ok"}
        elif n == "case":
            out = {"summary": "s", "category": "returns", "priority": "normal", "suggested_next_step": "n"}
        elif n == "research":
            out = {"customer_need": "return it", "key_points": [{"point": "eligible", "evidence_ids": ["D1"]}],
                   "must_say": ["refund amount"], "avoid": ["dates"]}
        elif n == "expert":
            out = {"assessment": "eligible", "must_include": ["refund"], "risks": ["none"], "confidence": 0.8}
        elif n == "debate":
            out = {"position": "offer the return", "arguments": ["D1 allows it"], "concessions": ["no extras"]}
        elif n == "thoughts":
            out = {"thoughts": [{"id": f"T{i}", "angle": "a", "thought": f"t{i}", "evidence_ids": ["D1"]} for i in range(1, 6)]}
        elif n == "thought_scores":
            out = {"scores": [{"id": f"T{i}", "supported": True, "relevance": 0.9, "keep": i < 4} for i in range(1, 6)],
                   "merges": [{"ids": ["T1", "T2"], "merged": "m"}], "order": ["M1", "T3"]}
        elif n == "reflection":
            out = {"lesson": "State the refund amount.", "applies_when": "returns"}
        elif n == "skill":
            out = {"name": "return ok", "description": "d", "template": "A return is possible; refund <amount>.",
                   "checklist": ["amount"]}
        elif n == "sop":
            out = {"name": "returns sop", "steps": ["state outcome", "state amount", "ask to confirm"], "pitfalls": ["dates"]}
        elif n == "pairwise":
            out = {"winner": "A", "reason": "more complete"}
        else:   # responder / reviser
            out = {"reply": GOOD, "citations": ["D1"], "asks_confirmation": True, "changes": ["c"]}
        c = LLMCall(call_id=f"c{len(self.calls)}", role=role, node=node, purpose=purpose, ok=True, parsed=out,
                    usage={"input_tokens": 100, "output_tokens": 20})
        if sink is not None:
            sink.append(c)
        return c


@pytest.fixture(autouse=True)
def fresh_db(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "OPS_DB", tmp_path / "ops.db")
    yield


def evidence() -> A.Evidence:
    from kartify import refund_engine as R
    o = store.fetch_order("O75592", "C1014")
    routing = {"reason": "change_of_mind", "item_opened": "no", "wants": "refund"}
    ev = A.gather_evidence("return_request", routing, o, "I want to return it", "C1014")
    assert ev.decision and R
    return ev


def ctx(fake, **kw) -> PT.Ctx:
    return PT.Ctx(llm=fake, ev=evidence(), query="I want to return it", history=[], rule="Set asks_confirmation=false.", mood="calm", intent="return_request", sink=[], run_id="t", **kw)


# ── every pattern composes and is graded ──────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("pid", PT.ORDER)
def test_every_pattern_composes_a_graded_reply(pid):
    fake = SchemaLLM()
    out = PT.run(pid, ctx(fake, params=X.params_for(pid)))
    assert not out["error"], out["error"]
    assert out["draft"]["reply"] == GOOD and out["crit"]["passed"] is True
    assert out["drafts"] and out["drafts"][-1]["passed"]
    assert out["totals"]["llm_calls"] == len(fake.calls) and out["totals"]["input_tokens"] == 100 * len(fake.calls)
    assert out["steps"], "the Admin page shows these"
    assert PT.dot(pid).startswith("digraph")


def test_pattern_call_counts_match_their_design():
    counts = {}
    for pid in ("single_pass", "self_consistency", "expert_ensemble", "researcher_writer_critic", "graph_of_thoughts"):
        fake = SchemaLLM()
        PT.run(pid, ctx(fake, params=X.params_for(pid)))
        counts[pid] = len(fake.calls)
    assert counts == {"single_pass": 2, "self_consistency": 6, "expert_ensemble": 5, "researcher_writer_critic": 3,
                      "graph_of_thoughts": 4}


def test_critique_loop_pattern_revises_until_it_passes():
    fake = SchemaLLM(fail_first=1)
    out = PT.run("critique_loop", ctx(fake, params={"max_revisions": 2}))
    assert out["crit"]["passed"] and out["revisions"] == 1 and len(out["drafts"]) == 2


def test_reflexion_writes_a_lesson_and_uses_it_next_time():
    out = PT.run("reflexion", ctx(SchemaLLM(fail_first=1)))
    assert out["crit"]["passed"] and len(PT.memories("lesson")) == 1
    fake = SchemaLLM()
    c = ctx(fake)
    PT.run("reflexion", c)
    assert "1 lesson" in c.steps[0]["summary"]
    assert "State the refund amount." in [p for p in [s for s in c.steps if s["name"] == "recall"][0]["detail"]]


def test_voyager_adds_a_skill_then_reuses_it():
    PT.run("voyager", ctx(SchemaLLM()))
    skills = PT.memories("skill")
    assert len(skills) == 1 and skills[0]["intent"] == "return_request"
    c = ctx(SchemaLLM())
    PT.run("voyager", c)
    assert c.steps[0]["name"] == "retrieve skill" and skills[0]["id"] in c.steps[0]["summary"]
    assert len(PT.memories("skill")) == 1 and PT.memories("skill")[0]["successes"] == 1


def test_learning_off_writes_nothing():
    PT.run("skill_builder", ctx(SchemaLLM(), learn=False))
    PT.run("voyager", ctx(SchemaLLM(), learn=False))
    assert PT.memories() == []


# ── the graph runs the session's pattern, records it, and saves the chat ─────────────────────────────────────
def run_session(pattern, fake, queries, **kw):
    G.LLM = lambda: fake
    s = G.Session("C1014", "O75592", source="chat", pattern=pattern, **kw)
    return s, [G.run_turn(s, q)[0] for q in queries]


@pytest.mark.parametrize("pid", ["single_pass", "expert_ensemble", "graph_of_thoughts"])
def test_graph_uses_the_compose_node_for_other_patterns(pid):
    s, (final,) = run_session(pid, SchemaLLM(), ["I want to return the speaker, it's sealed"])
    assert final["outcome"] == "answered" and final["final_response"] == GOOD
    nodes = [st["kind"] for st in s.turns[0]["steps"]]
    assert "compose" in nodes and "responder" not in nodes and "guard" in nodes
    rows = X.turn_runs(s.session_id, 0)
    assert [r["pattern"] for r in rows] == [pid] and rows[0]["role"] == "primary" and rows[0]["passed"] == 1


def test_default_pattern_comes_from_admin_settings():
    X.save_settings(default_pattern="debate")
    s = G.Session("C1014", "O75592", source="chat")
    assert s.pattern == "debate" and s.arm == ""
    assert G.Session("C1014", "O75592", source="scenario").pattern == "critique_loop"


def test_chat_history_is_saved_restored_and_continued():
    fake = SchemaLLM()
    s, _ = run_session("critique_loop", fake, ["I want to return the speaker, it's sealed"])
    assert [x["session_id"] for x in H.sessions("C1014")] == [s.session_id]
    data = H.load(s.session_id)
    assert data["turns"] == 1 and data["turn_rows"][0]["response"] == GOOD and data["turn_rows"][0]["record"]["steps"]
    r = H.restore(s.session_id)
    assert r.pending and r.pending["action"] == "create_return" and r.history == s.history
    G.LLM = lambda: fake
    final, _ = G.run_turn(r, "yes please")
    assert final["outcome"] == "action_done"
    assert H.load(s.session_id)["turns"] == 2
    assert H.sessions(query="return the speaker")[0]["session_id"] == s.session_id


def test_comparisons_run_on_the_same_evidence_without_side_effects():
    fake = SchemaLLM()
    s, _ = run_session("critique_loop", fake, ["I want to return the speaker, it's sealed"])
    before = len(store.list_table("return_requests")) + len(store.list_table("support_tickets"))
    out = G.run_alternatives(s, 0, ["single_pass", "debate", "critique_loop"], "compare")
    assert sorted(o["pattern"] for o in out) == ["debate", "single_pass"]          # the primary is not re-run
    assert len(store.list_table("return_requests")) + len(store.list_table("support_tickets")) == before
    rows = X.turn_runs(s.session_id, 0)
    assert rows[0]["role"] == "primary" and {r["role"] for r in rows[1:]} == {"compare"}


def test_turns_without_a_composed_reply_are_not_compared():
    G.LLM = lambda: SchemaLLM()
    s = G.Session("C1014", "O75592", source="chat", pattern="single_pass")
    G.run_turn(s, "bye")
    assert G.run_alternatives(s, 0, ["debate"]) == [] or not G.composed(s.results[0])


# ── A/B testing ───────────────────────────────────────────────────────────────────────────────────────────────
def test_assignment_is_sticky_and_follows_the_split():
    exp = X.create_experiment("t", "critique_loop", "single_pass", traffic_pct=25, allocation="canary")
    arms = [X.assign(f"s{i}")["arm"] for i in range(2000)]
    assert 0.21 < arms.count("B") / len(arms) < 0.29
    assert X.assign("s7") == X.assign("s7")
    srm = X.srm(*[X.assignments(exp["experiment_id"]).get(a, 0) for a in "AB"], 25)
    assert srm["ok"] and srm["p"] > 0.001


def test_canary_ramp_and_one_running_experiment():
    e1 = X.create_experiment("one", "critique_loop", "single_pass", traffic_pct=1)
    assert X.next_canary_step(1) == 5 and X.next_canary_step(50) == 100
    X.update_experiment(e1["experiment_id"], traffic_pct=5, why="ramp")
    assert [r["pct"] for r in X.experiment(e1["experiment_id"])["ramp"]] == [1, 5]
    e2 = X.create_experiment("two", "critique_loop", "debate")
    assert X.experiment(e1["experiment_id"])["status"] == "paused" and X.running_experiment()["experiment_id"] == e2["experiment_id"]


def test_sessions_get_their_arm_and_results_are_recorded_by_arm():
    X.create_experiment("t", "critique_loop", "single_pass", traffic_pct=50, allocation="fixed")
    seen = set()
    for i in range(12):
        s, _ = run_session("", SchemaLLM(), ["I want to return the speaker, it's sealed"])
        assert s.arm in "AB" and s.pattern == ("single_pass" if s.arm == "B" else "critique_loop")
        seen.add(s.arm)
    assert seen == {"A", "B"}
    a = X.analyse(X.running_experiment()["experiment_id"])
    assert a["arms"]["A"]["n"] + a["arms"]["B"]["n"] == 12 and a["recommendation"] == "keep running"


def test_auto_rollback_cuts_a_worse_treatment():
    exp = X.create_experiment("t", "critique_loop", "single_pass", traffic_pct=50, min_samples=5, rollback_drop=0.1)
    eid = exp["experiment_id"]
    for i in range(6):
        for arm, q in (("A", 0.95 - 0.01 * i), ("B", 0.4 + 0.01 * i)):
            g = q
            res = {"draft": {"reply": "x"}, "drafts": [], "crit": {"groundedness": g, "precision": g, "completeness": g,
                                                                    "policy_ok": True, "det_issues": [], "passed": q > 0.8},
                   "totals": {"llm_calls": 2}, "latency_s": 1.0}
            X.record_run(session_id=f"{arm}{i}", turn_index=0, turn_run_id="r", source="chat", customer_id="C", order_id="O",
                         query="q", intent="i", decision="d", pattern="p", role="ab", result=res, arm=arm, experiment_id=eid)
    e = X.experiment(eid)
    assert e["status"] == "rolled_back" and e["traffic_pct"] == 0 and "auto-rollback" in e["ramp"][-1]["why"]


def test_bandit_shifts_traffic_to_the_better_arm():
    exp = X.create_experiment("b", "critique_loop", "single_pass", allocation="bandit")
    eid = exp["experiment_id"]
    for i in range(20):
        for arm, ok in (("A", i % 3 == 0), ("B", True)):
            res = {"draft": {}, "drafts": [], "crit": {"groundedness": 1, "precision": 1, "completeness": 1, "policy_ok": True,
                                                      "det_issues": [], "passed": ok}, "totals": {}, "latency_s": 1}
            X.record_run(session_id=f"{arm}{i}", turn_index=0, turn_run_id="r", source="chat", customer_id="C", order_id="O",
                         query="q", intent="i", decision="d", pattern="p", role="ab", result=res, arm=arm, experiment_id=eid)
    assert X.treatment_share(X.experiment(eid)) > 80


# ── statistics, checked against SciPy where it is installed ───────────────────────────────────────────────────
def test_welch_matches_scipy():
    stats = pytest.importorskip("scipy.stats")
    a, b = [0.7, 0.8, 0.75, 0.9, 0.65, 0.85, 0.8], [0.9, 0.95, 0.85, 1.0, 0.92, 0.88]
    ours = X.welch(a, b)
    ref = stats.ttest_ind(b, a, equal_var=False)
    assert abs(ours["t"] - ref.statistic) < 1e-9 and abs(ours["p"] - ref.pvalue) < 1e-6


def test_two_proportions_and_power():
    r = X.two_proportions(60, 100, 75, 100)
    pooled = 135 / 200
    z = 0.15 / (pooled * (1 - pooled) * (2 / 100)) ** 0.5            # 2.2645, the pooled two-proportion z
    assert abs(r["z"] - z) < 1e-9 and r["p_b_better"] > 0.95
    stats = pytest.importorskip("scipy.stats")
    assert abs(r["p"] - 2 * stats.norm.sf(z)) < 1e-9
    assert 600 < X.sample_size(0.7, 0.05) < 2700 and X.sample_size(0.7, 0.10) < X.sample_size(0.7, 0.05)


def test_elo_and_leaderboard():
    for _ in range(3):
        X.prefer("s", 0, "debate", ["single_pass"])
    board = X.elo()
    assert board[0]["pattern"] == "debate" and board[0]["elo"] > 1000 > board[1]["elo"]


def test_publish_and_load_round_trip(tmp_path):
    X.create_experiment("t", "critique_loop", "single_pass")
    run_session("single_pass", SchemaLLM(), ["I want to return the speaker, it's sealed"])
    counts = X.export_published(tmp_path)
    assert counts["experiments"] == 1 and counts["pattern_runs"] == 1
    C.OPS_DB = tmp_path / "fresh.db"
    n = X.load_published(tmp_path)
    assert n["experiments"] == 1 and n["pattern_runs"] == 1
    assert X.load_published(tmp_path)["pattern_runs"] == 0                 # idempotent
    e = X.experiments_list()[0]
    assert e["source"] == "published" and e["status"] == "finished" and X.running_experiment() is None
    with pytest.raises(PermissionError):
        X.update_experiment(e["experiment_id"], status="running")


def test_settings_reject_unknown_keys_and_patterns():
    with pytest.raises(KeyError):
        X.save_settings(nope=1)
    X.save_settings(default_pattern="not-a-pattern", shadow_patterns=["debate", "nope"])
    st = X.settings()
    assert st["default_pattern"] == "critique_loop" and st["shadow_patterns"] == ["debate"]


def test_progress_callbacks_run_in_the_callers_thread():
    """Streamlit can only draw from the page's own thread (a worker thread raises NoSessionContext)."""
    import threading
    me, seen = threading.get_ident(), []
    s, _ = run_session("critique_loop", SchemaLLM(), ["I want to return the speaker, it's sealed"])
    G.LLM = lambda: SchemaLLM()
    G.run_alternatives(s, 0, ["single_pass", "debate"], on_done=lambda pid, out: seen.append(threading.get_ident()))
    from kartify import traffic
    traffic._pooled(lambda x: x * 2, [1, 2, 3], 3, on_done=lambda i, out: seen.append(threading.get_ident()))
    assert len(seen) == 5 and set(seen) == {me}


def test_primary_run_records_what_the_customer_got():
    """A draft can pass the critic and still be blocked by the output guard: the card must not say 'answered'."""
    class Blocking(SchemaLLM):
        def call(self, role, node, purpose, prompt, schema=None, schema_name="", sink=None, run_id="-", user_text=None):
            c = super().call(role, node, purpose, prompt, schema, schema_name, sink, run_id, user_text)
            if schema_name == "guard":
                c.parsed = {"response_safety": "BLOCK", "conversation_health": "SAFE", "reason": "test block"}
            return c
    from kartify import llm as L
    if not L.local_guard_on():
        pytest.skip("the local guard only runs outside gateway mode")
    s, (final,) = run_session("single_pass", Blocking(), ["I want to return the speaker, it's sealed"])
    row = X.turn_runs(s.session_id, 0)[0]
    assert final["outcome"] == "blocked" and row["passed"] == 1 and row["outcome"] == "blocked"


# ── Optuna ────────────────────────────────────────────────────────────────────────────────────────────────────
def test_workflow_runs_become_optuna_trials(tmp_path, monkeypatch):
    pytest.importorskip("optuna")
    from kartify import optuna_lab as O
    monkeypatch.setattr(O, "JOURNAL", tmp_path / "optuna.journal")
    monkeypatch.setattr(O, "PUBLISHED_JOURNAL", tmp_path / "none.journal")
    monkeypatch.setattr(O, "_STORAGE", None)
    s, _ = run_session("critique_loop", SchemaLLM(), ["I want to return the speaker, it's sealed"])
    G.LLM = lambda: SchemaLLM()
    G.run_alternatives(s, 0, ["single_pass", "debate"])
    assert O.sync_workflow_trials() == 3 and O.sync_workflow_trials() == 0           # idempotent
    df = O.trials_frame(O.WORKFLOWS)
    assert set(df["param_pattern"]) == {"critique_loop", "single_pass", "debate"} and {"quality", "latency_s", "cost_usd"} <= set(df)
    assert O.pareto(O.WORKFLOWS)


def test_optuna_dashboard_is_served_under_its_prefix(tmp_path, monkeypatch):
    pytest.importorskip("optuna_dashboard")
    from starlette.applications import Starlette
    from starlette.routing import Mount
    from starlette.testclient import TestClient

    from kartify import optuna_lab as O
    monkeypatch.setattr(O, "JOURNAL", tmp_path / "optuna.journal")
    monkeypatch.setattr(O, "PUBLISHED_JOURNAL", tmp_path / "none.journal")
    monkeypatch.setattr(O, "_STORAGE", None)
    c = TestClient(Starlette(routes=[Mount("/optuna", app=O.LazyDashboard())]))
    assert c.get("/optuna/", follow_redirects=False).headers["location"] == "/optuna/dashboard"
    assert 'src="/optuna/static/bundle.js"' in c.get("/optuna/dashboard/studies/0").text
    js = c.get("/optuna/static/bundle.js").text
    assert '}("/optuna")' in js and 'url_prefix:"/optuna/dashboard"' in js
    assert {s["study_name"] for s in c.get("/optuna/api/studies").json()["study_summaries"]} == {O.WORKFLOWS, O.TUNING}
    with pytest.raises(RuntimeError):
        O._rewrite_bundle("a bundle from another version")


def test_parameter_importance_needs_no_scikit_learn(tmp_path, monkeypatch):
    optuna = pytest.importorskip("optuna")
    import sys

    from kartify import optuna_lab as O
    monkeypatch.setattr(O, "JOURNAL", tmp_path / "optuna.journal")
    monkeypatch.setattr(O, "_STORAGE", None)
    monkeypatch.setattr(O, "PUBLISHED_JOURNAL", tmp_path / "none.journal")
    s = O.study(O.TUNING)
    for i, (pat, v) in enumerate([("a", 0.9), ("a", 0.88), ("b", 0.4), ("b", 0.42), ("a", 0.91)]):
        s.add_trial(optuna.trial.create_trial(params={"pattern": pat}, value=v,
                                              distributions={"pattern": optuna.distributions.CategoricalDistribution(["a", "b"])}))
    before = "sklearn" in sys.modules
    imp = O.importances(O.TUNING)
    assert imp["pattern"] > 0.99 and ("sklearn" in sys.modules) == before


def test_tuning_with_a_new_pattern_set_starts_a_new_study(tmp_path, monkeypatch):
    pytest.importorskip("optuna")
    from kartify import optuna_lab as O, traffic
    monkeypatch.setattr(O, "JOURNAL", tmp_path / "optuna.journal")
    monkeypatch.setattr(O, "_STORAGE", None)
    monkeypatch.setattr(O, "PUBLISHED_JOURNAL", tmp_path / "none.journal")
    fake = {"crit": {"groundedness": 0.9, "precision": 0.9, "completeness": 0.9, "policy_ok": True, "passed": True},
            "drafts": [{}], "totals": {"input_tokens": 100, "output_tokens": 50, "llm_calls": 1}, "latency_s": 1.0}
    monkeypatch.setattr(traffic, "run_pattern_on_case", lambda *a, **k: fake)
    cases = [{"id": "c1"}]
    O.tune(2, ["single_pass", "voyager"], cases)
    assert O.latest_tuning() == O.TUNING
    best = O.tune(2, ["single_pass", "critique_loop"], cases)        # was: every trial failed (dynamic value space)
    assert O.latest_tuning() == O.TUNING + "-2" and best["value"] > 0
    assert all(t.state.name == "COMPLETE" for t in O.study(O.TUNING + "-2").get_trials())
    O.tune(1, ["single_pass", "critique_loop"], cases)               # the same set reuses the latest study
    assert O.tuning_studies() == [O.TUNING, O.TUNING + "-2"] and len(O.study(O.TUNING + "-2").get_trials()) == 3


def test_app_imports_config_only_after_embedded_mlflow_sets_the_uri():
    # config reads MLFLOW_TRACKING_URI once at import; importing it before embedded_mlflow.start() left tracing off
    # on Render, so published scenario sessions were never copied into MLflow and their links could not work.
    import ast
    from pathlib import Path
    tree = ast.parse((Path(__file__).resolve().parents[1] / "app.py").read_text())
    start = next(n.lineno for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "start"
                 and getattr(n.func.value, "id", "") == "embedded_mlflow")
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and n.module == "kartify" and any(a.name == "config" for a in n.names):
            assert n.lineno > start
        if isinstance(n, ast.ImportFrom) and (n.module or "").startswith("kartify.") and n.col_offset == 0:
            assert n.lineno > start, n.module


def _flag_app():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import streamlit as st
    from ui import admin_flag
    st.write(f"state={admin_flag.sync()!r}")


def test_admin_view_is_off_until_the_browser_says_so():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_function(_flag_app, default_timeout=30).run()
    assert not at.exception
    assert at.markdown[-1].value == "state=None"            # no browser answer yet: Admin stays hidden
    at.session_state["is_admin"] = False
    assert at.run().markdown[-1].value == "state=False"


def test_admin_query_parameter_asks_the_browser_to_set_the_key():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_function(_flag_app, default_timeout=30)
    at.query_params["admin"] = "on"
    at.run()
    assert not at.exception and at.session_state["_admin_set"] is True
    assert "admin" not in at.query_params                   # removed so a reload does not set it again
    assert at.markdown[-1].value == "state=None"            # shown only once the browser confirms


def test_admin_page_is_read_only_without_the_flag(monkeypatch):
    from ui import admin
    monkeypatch.setattr(admin.admin_flag, "is_admin", lambda: False)
    assert admin._gate() is False
    monkeypatch.setattr(admin.admin_flag, "is_admin", lambda: True)
    monkeypatch.setattr(admin.C, "ADMIN_PASSWORD", "")
    assert admin._gate() is True


# ── pattern pages: every step a pattern can record has a node in its diagram ──────────────────────────────────
@pytest.mark.parametrize("pid", PT.ORDER)
def test_pattern_page_flow_covers_every_step(pid):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs"))
    import build_pattern_docs as B
    names = set()
    for fail_first in (0, 1, 9):                 # pass first time, one fix, never passes (every failure branch)
        for _ in range(2):                       # learning patterns: cold, then warm (memory written by the first run)
            out = PT.run(pid, ctx(SchemaLLM(fail_first), params=X.params_for(pid)))
            names |= {s["name"] for s in out["steps"]}
    assert all(B.node_for(pid, n) for n in names), {n for n in names if not B.node_for(pid, n)}
    svg = B.flow_svg(pid)
    assert svg.startswith("<svg") and svg.count('class="node"') == len(B.FLOWS[pid]["nodes"])
