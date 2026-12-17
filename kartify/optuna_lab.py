"""Optuna for workflow experiments.

Two studies in one journal file (RUNS_DIR/optuna.journal, append-only JSON lines, so it can be committed):

    kartify-workflows   multi-objective: every recorded workflow run (chat, A/B, shadow, comparison) becomes a trial
                        with params {pattern} and values (quality ↑, latency ↓, cost ↓). The dashboard's Pareto front
                        shows which patterns are worth their cost.
    kartify-tuning      single objective: TPE searches pattern + its settings (revisions, N paths, thoughts) on the
                        golden questions, utility = quality - cost penalty - latency penalty, with a median pruner
                        stopping weak trials early.

The Optuna Dashboard is mounted at /optuna by app.py when KARTIFY_OPTUNA_DASHBOARD=on (default locally, off on Render:
it imports scikit-learn + SciPy, ~110 MB). The Admin page draws its own charts from the same studies either way.
"""
from __future__ import annotations

import shutil
import threading
import warnings

from kartify import config as C, experiments
from kartify.logging_setup import get_logger

log = get_logger("kartify.optuna")
WORKFLOWS, TUNING = "kartify-workflows", "kartify-tuning"
JOURNAL = C.RUNS_DIR / "optuna.journal"
PUBLISHED_JOURNAL = experiments.PUBLISHED / "optuna.journal"
_LOCK = threading.Lock()
_STORAGE = None

# utility = quality - COST_WEIGHT * (cost per turn in cents) - LATENCY_WEIGHT * (seconds / 10)
COST_WEIGHT, LATENCY_WEIGHT = 0.5, 0.05


def available() -> bool:
    try:
        import optuna  # noqa: F401
        return True
    except ImportError:
        return False


def storage():
    """The journal storage; on first use a deployment starts from the published journal."""
    global _STORAGE
    if _STORAGE is None:
        import optuna
        from optuna.storages.journal import JournalFileBackend
        JOURNAL.parent.mkdir(parents=True, exist_ok=True)
        if not JOURNAL.exists() and PUBLISHED_JOURNAL.exists():
            shutil.copy(PUBLISHED_JOURNAL, JOURNAL)
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        _STORAGE = optuna.storages.JournalStorage(JournalFileBackend(str(JOURNAL)))
    return _STORAGE


def study(name: str):
    import optuna
    warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)
    if name == WORKFLOWS:
        return optuna.create_study(study_name=name, storage=storage(), load_if_exists=True,
                                   directions=["maximize", "minimize", "minimize"])
    return optuna.create_study(study_name=name, storage=storage(), load_if_exists=True, direction="maximize",
                               sampler=optuna.samplers.TPESampler(seed=7, multivariate=True, group=True),
                               pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=1))


def tuning_studies() -> list[str]:
    """Tuning studies, oldest first. A new one (kartify-tuning-2, -3 ...) starts when the pattern set changes, because
    Optuna cannot change a categorical parameter's choices inside one study."""
    import optuna
    try:
        names = optuna.get_all_study_names(storage())
    except Exception:
        return []
    gen = lambda n: 1 if n == TUNING else int(n.rsplit("-", 1)[1])  # noqa: E731
    return sorted((n for n in names if n == TUNING or (n.startswith(TUNING + "-") and n.rsplit("-", 1)[1].isdigit())), key=gen)


def latest_tuning() -> str:
    return (tuning_studies() or [TUNING])[-1]


def _pattern_choices(name: str):
    for t in study(name).get_trials(deepcopy=False):
        d = t.distributions.get("pattern")
        if d is not None:
            return tuple(d.choices)
    return None


def utility(quality: float, cost_usd: float, latency_s: float) -> float:
    return round(quality - COST_WEIGHT * cost_usd * 100 - LATENCY_WEIGHT * latency_s / 10, 4)


def sync_workflow_trials() -> int:
    """Add every recorded workflow run that is not yet a trial. Returns how many were added."""
    import optuna
    from optuna.distributions import CategoricalDistribution
    from kartify import patterns
    with _LOCK:
        s = study(WORKFLOWS)
        if not s.user_attrs.get("metric_names"):
            s.set_user_attr("metric_names", ["quality", "latency_s", "cost_usd"])
            s.set_metric_names(["quality", "latency_s", "cost_usd"])
        done = {t.user_attrs.get("run_id") for t in s.get_trials(deepcopy=False)}
        dist = {"pattern": CategoricalDistribution(patterns.ORDER)}
        added = 0
        for r in experiments.runs():
            if r["id"] in done or r["quality"] is None or r["error"] or r["pattern"] not in patterns.PATTERNS:
                continue
            s.add_trial(optuna.trial.create_trial(
                params={"pattern": r["pattern"]}, distributions=dist,
                values=[r["quality"], r["latency_s"] or 0.0, r["cost_usd"] or 0.0],
                user_attrs={"run_id": r["id"], "role": r["role"], "intent": r["intent"], "arm": r["arm"] or "",
                            "passed": bool(r["passed"]), "source": r["source"], "published": bool(r["published"])}))
            added += 1
        return added


SEARCH = {   # conditional search space: only the chosen pattern's own settings are suggested
    "critique_loop": lambda t: {"max_revisions": t.suggest_int("max_revisions", 0, 3)},
    "self_consistency": lambda t: {"n": t.suggest_int("n", 2, 4)},
    "graph_of_thoughts": lambda t: {"k": t.suggest_int("k", 3, 6)},
    "researcher_writer_critic": lambda t: {"max_fixes": t.suggest_int("max_fixes", 0, 2)},
    "debate": lambda t: {"rounds": t.suggest_int("rounds", 1, 2)},
}


def tune(n_trials: int, pattern_ids: list[str], prepared: list[dict], on_trial=None) -> dict:
    """TPE over pattern + settings on prepared golden cases (traffic.prepare). Each case is one pruning step."""
    import optuna
    from kartify import traffic

    def objective(trial):
        pid = trial.suggest_categorical("pattern", pattern_ids)
        params = SEARCH.get(pid, lambda t: {})(trial)
        utils, quals, costs, lats = [], [], [], []
        for step, case in enumerate(prepared):
            out = traffic.run_pattern_on_case(pid, case, params={**experiments.params_for(pid), **params}, role="tune")
            q = experiments.quality(out["crit"], (out["drafts"] or [None])[-1]) or 0.0
            cost = experiments.cost_usd(out["totals"]["input_tokens"], out["totals"]["output_tokens"])
            quals.append(q), costs.append(cost), lats.append(out["latency_s"])
            utils.append(utility(q, cost, out["latency_s"]))
            trial.report(sum(utils) / len(utils), step)
            if trial.should_prune():
                trial.set_user_attr("cases_run", step + 1)
                raise optuna.TrialPruned()
        trial.set_user_attr("quality", round(sum(quals) / len(quals), 4))
        trial.set_user_attr("cost_usd", round(sum(costs) / len(costs), 6))
        trial.set_user_attr("latency_s", round(sum(lats) / len(lats), 2))
        trial.set_user_attr("cases_run", len(prepared))
        return sum(utils) / len(utils)

    name = latest_tuning()
    choices = _pattern_choices(name)
    if choices is not None and choices != tuple(pattern_ids):
        name = f"{TUNING}-{len(tuning_studies()) + 1}"
    s = study(name)
    s.set_user_attr("patterns", list(pattern_ids))
    s.set_user_attr("utility", f"quality - {COST_WEIGHT} x cents per turn - {LATENCY_WEIGHT} x (seconds / 10)")
    s.set_user_attr("cases", [c["id"] for c in prepared])
    cb = [lambda st, t: on_trial(t)] if on_trial else []
    s.optimize(objective, n_trials=n_trials, callbacks=cb, catch=(Exception,))
    try:
        best = {"value": s.best_value, "params": s.best_params, "trial": s.best_trial.number}
    except ValueError:
        best = {}
    return best


def trials_frame(name: str):
    """One row per trial. Columns use param_* / attr_* (no dots: Vega-Lite reads a dot as a nested field)."""
    import pandas as pd
    try:
        s = study(name)
    except Exception:
        return pd.DataFrame()
    rows = []
    for t in s.get_trials(deepcopy=False):
        rows.append({"trial": t.number, "state": t.state.name, **{f"param_{k}": v for k, v in t.params.items()},
                     **({"value": t.value} if t.values and len(t.values) == 1 else {}),
                     **({"quality": t.values[0], "latency_s": t.values[1], "cost_usd": t.values[2]} if t.values and len(t.values) == 3 else {}),
                     **{f"attr_{k}": v for k, v in t.user_attrs.items()},
                     "intermediate": dict(t.intermediate_values)})
    return pd.DataFrame(rows)


def pareto(name: str = WORKFLOWS) -> list[int]:
    try:
        return [t.number for t in study(name).best_trials]
    except Exception:
        return []


def importances(name: str = TUNING) -> dict:
    """Share of the objective's variance explained by each parameter (eta squared, between-group / total variance over
    the completed trials that have it). Pure Python on purpose: Optuna's fANOVA imports scikit-learn and SciPy (~75 MB),
    too much for Render's 512 MB; the Optuna Dashboard shows fANOVA where it runs."""
    try:
        trials = [t for t in study(name).get_trials(deepcopy=False) if t.state.name == "COMPLETE" and t.value is not None]
    except Exception:
        return {}
    out = {}
    for p in sorted({k for t in trials for k in t.params}):
        ts = [t for t in trials if p in t.params]
        if len(ts) < 3:
            continue
        vals = [t.value for t in ts]
        mean = sum(vals) / len(vals)
        total = sum((v - mean) ** 2 for v in vals)
        groups: dict = {}
        for t in ts:
            groups.setdefault(t.params[p], []).append(t.value)
        between = sum(len(g) * (sum(g) / len(g) - mean) ** 2 for g in groups.values())
        out[p] = round(between / total, 4) if total > 0 else 0.0
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def publish() -> bool:
    if JOURNAL.exists():
        experiments.PUBLISHED.mkdir(parents=True, exist_ok=True)
        shutil.copy(JOURNAL, PUBLISHED_JOURNAL)
        return True
    return False


# ── the dashboard, mounted lazily at /optuna ───────────────────────────────────────────────────────────────────
PREFIX = "/optuna"


def _rewrite_bundle(js: str) -> str:
    """optuna-dashboard 0.21 assumes it is served at the site root: its API client gets no base URL and its router
    uses /dashboard. Give both the /optuna prefix. Checked by a test, so a new version that changes this fails loudly."""
    import re
    js, n1 = re.subn(r'\}\(void 0\),(\w+\$?)=\(\{children:e\}\)=>', '}("' + PREFIX + r'"),\1=({children:e})=>', js, count=1)
    js, n2 = re.subn(r'url_prefix:"/dashboard"', f'url_prefix:"{PREFIX}/dashboard"', js, count=1)
    if n1 != 1 or n2 != 1:
        raise RuntimeError("this optuna-dashboard version cannot be served under /optuna (pin optuna-dashboard==0.21.0)")
    return js


class LazyDashboard:
    """An ASGI app that imports optuna-dashboard on the first request (it costs ~110 MB) and serves it under /optuna:
    the page and its script are rewritten for the prefix, the API calls go to the dashboard's own WSGI app."""

    def __init__(self):
        self._app = self._html = self._js = None
        self._error = ""

    def _load(self):
        from pathlib import Path

        import optuna_dashboard
        from a2wsgi import WSGIMiddleware
        from optuna_dashboard import wsgi
        base = Path(optuna_dashboard.__file__).parent
        self._js = _rewrite_bundle((base / "public" / "bundle.js").read_text()).encode()
        self._html = (base / "index.html").read_text().replace('src="/static/bundle.js"',
                                                               f'src="{PREFIX}/static/bundle.js"').encode()
        for name in (WORKFLOWS, TUNING):                  # both studies exist before the first page
            study(name)
        self._app = WSGIMiddleware(wsgi(storage()))

    async def __call__(self, scope, receive, send):
        from starlette.responses import PlainTextResponse, RedirectResponse, Response
        if self._app is None and not self._error:
            try:
                self._load()
            except Exception as exc:                       # missing package, unsupported version
                self._error = f"Optuna Dashboard unavailable: {exc}"
        path = scope.get("path", "")
        rel = path[len(PREFIX):] if path.startswith(PREFIX) else path
        if self._error:
            resp = PlainTextResponse(self._error, status_code=503)
        elif rel in ("", "/"):
            resp = RedirectResponse(f"{PREFIX}/dashboard")
        elif rel == "/static/bundle.js":
            resp = Response(self._js, media_type="application/javascript", headers={"Cache-Control": "no-cache"})
        elif rel == "/dashboard" or rel.startswith("/dashboard/"):
            resp = Response(self._html, media_type="text/html; charset=utf-8", headers={"Cache-Control": "no-cache"})
        else:
            await self._app(scope, receive, send)
            return
        await resp(scope, receive, send)
