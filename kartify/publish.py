"""Run the workflow experiments locally and publish their results for deployments that cannot run them (Render free).

    scripts/publish_results.sh                      everything below, ~10-20 min with gpt-4o-mini
    python -m kartify.publish --cases 4 --ab 20 --trials 6      a smaller run

Steps (each one is recorded as it would be in the app):
    1. offline comparison   every pattern on the same golden questions, graded by the same critic       (role eval)
    2. pairwise judge       an LLM judge compares the default pattern's reply with each other pattern's   (Elo)
    3. A/B: fixed split     critique loop vs single pass, 50/50, with shadow runs                       (role ab/shadow)
    4. A/B: canary          critique loop vs a candidate, ramped 10% -> 25% -> 50% as the guardrail stays green
    5. Optuna               TPE tuning over pattern + settings; every run above also becomes a trial in the Pareto study
    6. export               experiments/published/experiments.json + optuna.journal, committed with the repo

It uses its OWN database (runs/publish/), never your local chats, so nothing private is exported.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "runs" / "publish"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", type=int, default=6, help="golden questions for the offline comparison and tuning")
    ap.add_argument("--patterns", default="", help="comma-separated pattern ids (default: all)")
    ap.add_argument("--ab", type=int, default=30, help="simulated sessions per A/B experiment")
    ap.add_argument("--candidate", default="expert_ensemble", help="the canary experiment's treatment")
    ap.add_argument("--trials", type=int, default=10, help="Optuna tuning trials")
    ap.add_argument("--judge-cases", type=int, default=3, help="questions to run the pairwise judge on")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--only", choices=["optuna"], help="with --keep: rerun only the Optuna step and re-export")
    ap.add_argument("--keep", action="store_true", help="add to the previous publish database instead of starting fresh")
    a = ap.parse_args(argv)

    if a.only and not a.keep:
        ap.error("--only needs --keep (it reuses the previous publish database)")
    if not a.keep and WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True, exist_ok=True)
    os.environ["KARTIFY_OPS_DB"] = str(WORK / "ops.db")
    os.environ["KARTIFY_RUNS_DIR"] = str(WORK)
    (WORK / "optuna.journal").touch()   # an empty journal: a publish starts fresh, not from the last published journal
    os.environ.setdefault("KARTIFY_LOG_LEVEL", "WARNING")         # the console shows this script's own progress lines
    sys.path.insert(0, str(ROOT))
    from kartify import config as C, experiments as X, llm, optuna_lab as O, patterns, traffic
    from kartify.graph import run_alternatives  # noqa: F401  (import check)
    C.ensure_dirs()
    if llm.mode() == "none":
        print("No model access: sign in to the Codex CLI or set OPENAI_API_KEY.")
        return 1
    pats = [p for p in (a.patterns.split(",") if a.patterns else patterns.ORDER) if p in patterns.PATTERNS]
    t0 = time.time()

    def say(msg):
        print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)

    say(f"model route: {llm.describe()['mode']} · patterns: {', '.join(pats)}")
    # 1. offline comparison
    ids = [c["id"] for c in traffic.cases()][: a.cases]
    prepared = traffic.prepare(ids, on_done=lambda c, ok: say(f"evidence {'✅' if ok else '⏭️ (no composed reply)'} {c['title']}"))
    if a.only:
        a.judge_cases = a.ab = 0
    if not a.only:
        traffic.compare_offline(pats, prepared, on_done=lambda pid, c, out: say(
            f"compare {'✅' if out['crit'].get('passed') else '❌'} {pid:<26} {c['id']:<24} {out['latency_s']:5.1f}s "
            f"{out['totals']['llm_calls']} calls" + (f" ERROR {out['error'][:80]}" if out["error"] else "")))
    # 2. pairwise judge: the default pattern vs each other pattern
    rows = X.runs(roles=("eval",))
    for c in prepared[: a.judge_cases]:
        base = next((r for r in rows if r["session_id"] == c["session_id"] and r["pattern"] == "critique_loop" and not r["error"]), None)
        for r in [r for r in rows if r["session_id"] == c["session_id"] and r["pattern"] != "critique_loop" and not r["error"]]:
            if not base:
                break
            v = traffic.pairwise_judge(c["question"], c["evidence"], base["reply"], r["reply"])
            if v["winner"] != "tie":
                win, lose = ("critique_loop", r["pattern"]) if v["winner"] == "A" else (r["pattern"], "critique_loop")
                X.prefer(c["session_id"], 0, win, [lose], judge="llm", reason=v["reason"])
            say(f"judge {c['id']}: critique_loop vs {r['pattern']} -> {v['winner']}")
    # 3. A/B fixed split with shadow runs
    if a.ab:
        e = X.create_experiment("Critique loop vs single pass (fixed 50/50)", "critique_loop", "single_pass", 50, "fixed",
                                min_samples=max(5, a.ab // 4), notes="published demo: simulated golden-question traffic")
        traffic.simulate_ab(a.ab, seed=11, workers=a.workers, shadow=["graph_of_thoughts", "voyager"],
                            on_done=lambda i, r: say(f"A/B {e['experiment_id']} #{i + 1} arm {r['arm']} {r['pattern']:<16} "
                                                     f"{'✅' if r['passed'] else '❌'} {r['outcome']}"))
        X.update_experiment(e["experiment_id"], status="finished")
        # 4. canary ramp
        e = X.create_experiment(f"Canary: {patterns.PATTERNS[a.candidate].name}", "critique_loop", a.candidate, 10, "canary",
                                min_samples=max(5, a.ab // 6), notes="published demo: canary ramp 10 -> 25 -> 50%")
        for step, (n, nxt) in enumerate(((a.ab // 3, 25), (a.ab // 3, 50), (a.ab - 2 * (a.ab // 3), None))):
            traffic.simulate_ab(n, seed=100 + step, workers=a.workers, on_done=lambda i, r: say(
                f"canary {X.experiment(e['experiment_id'])['traffic_pct']:.0f}% arm {r['arm']} {r['pattern']:<16} "
                f"{'✅' if r['passed'] else '❌'}"))
            cur = X.experiment(e["experiment_id"])
            if cur["status"] != "running":
                say(f"canary stopped by its guardrail: {cur['ramp'][-1]['why']}")
                break
            if nxt:
                X.update_experiment(e["experiment_id"], traffic_pct=nxt, why="canary ramp: guardrail green")
                say(f"canary ramped to {nxt}%")
        if X.experiment(e["experiment_id"])["status"] == "running":
            X.update_experiment(e["experiment_id"], status="finished")
    # 5. Optuna
    if a.trials and O.available():
        best = O.tune(a.trials, [p for p in pats if p in O.SEARCH or p in ("single_pass", "expert_ensemble", "voyager")],
                      prepared[: min(3, len(prepared))], on_trial=lambda t: say(
                          f"optuna trial {t.number} {t.state.name} {t.params} " + (f"{t.value:.3f}" if t.value is not None else "")))
        say(f"optuna best: {best}")
    if O.available():
        say(f"optuna workflow trials added: {O.sync_workflow_trials()}")
    # 6. export
    counts = X.export_published()
    O.publish()
    say(f"published to experiments/published/: {counts} + optuna.journal")
    for r in X.leaderboard():
        say(f"  {r['pattern']:<26} runs {r['runs']:3d} pass {r['pass_rate']:.0%} quality {(r['quality'] or 0):.2f} "
            f"p50 {r['latency_p50']:.1f}s ${r['cost_per_turn'] * 1000:.2f}/1k")
    return 0


if __name__ == "__main__":
    sys.exit(main())
