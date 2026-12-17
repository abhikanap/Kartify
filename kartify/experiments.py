"""Admin controls, A/B tests, shadow tests and the measurements behind them.

    settings        default workflow pattern, its parameters, shadow patterns, comparison and learning switches
    ab_experiments  control vs treatment, traffic split (fixed, canary ramp or Thompson bandit), auto-rollback guardrail
    ab_assignments  which arm each chat session got (sticky: one session, one arm)
    pattern_runs    one row per workflow run on a turn: primary, A/B arm, comparison or shadow, with its scores

Everything is in the operations database (KARTIFY_OPS_DB). Results produced locally can be published with
`scripts/publish_results.sh` into experiments/published/, which the app loads on start, so a deployment that cannot run
the work itself (Render free) still shows real data.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from kartify import config as C

_LOCK = threading.Lock()
PUBLISHED = C.ROOT / "experiments" / "published"
CANARY_STEPS = [1, 5, 10, 25, 50, 100]

DEFAULTS = {
    "default_pattern": "critique_loop",
    "pattern_params": {},                       # {pattern_id: {param: value}}
    "shadow_enabled": False,
    "shadow_patterns": [],
    "shadow_sample_pct": 100,
    "compare_in_chat": True,                    # customers of the demo may pick workflows to compare per session
    "learning_enabled": True,                   # Voyager / skill builder / Reflexion write to their memories
    "show_scores_in_chat": True,
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _db():
    C.OPS_DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(C.OPS_DB, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE IF NOT EXISTS app_settings (key TEXT PRIMARY KEY, value TEXT)")
    conn.execute("""CREATE TABLE IF NOT EXISTS ab_experiments (
        experiment_id TEXT PRIMARY KEY, name TEXT, control TEXT, treatment TEXT, traffic_pct REAL, allocation TEXT,
        status TEXT, primary_metric TEXT, min_samples INTEGER, auto_rollback INTEGER, rollback_drop REAL,
        ramp TEXT, created_at TEXT, updated_at TEXT, notes TEXT, source TEXT DEFAULT 'local')""")
    conn.execute("""CREATE TABLE IF NOT EXISTS ab_assignments (
        session_id TEXT, experiment_id TEXT, arm TEXT, pattern TEXT, assigned_at TEXT, bucket REAL,
        PRIMARY KEY (session_id, experiment_id))""")
    conn.execute("""CREATE TABLE IF NOT EXISTS pattern_runs (
        id TEXT PRIMARY KEY, created_at TEXT, session_id TEXT, turn_index INTEGER, turn_run_id TEXT, source TEXT,
        customer_id TEXT, order_id TEXT, query TEXT, intent TEXT, decision TEXT, pattern TEXT, role TEXT, arm TEXT,
        experiment_id TEXT, reply TEXT, passed INTEGER, score REAL, quality REAL, groundedness REAL, precision REAL,
        completeness REAL, policy_ok INTEGER, det_issues INTEGER, latency_s REAL, llm_calls INTEGER, input_tokens INTEGER,
        output_tokens INTEGER, cost_usd REAL, revisions INTEGER, steps TEXT, error TEXT, thumbs INTEGER, preferred INTEGER DEFAULT 0,
        published INTEGER DEFAULT 0)""")
    if "outcome" not in _cols(conn, "pattern_runs"):          # added after the first release of this table
        conn.execute("ALTER TABLE pattern_runs ADD COLUMN outcome TEXT DEFAULT ''")
    conn.execute("CREATE INDEX IF NOT EXISTS pr_turn ON pattern_runs (session_id, turn_index)")
    conn.execute("CREATE INDEX IF NOT EXISTS pr_exp ON pattern_runs (experiment_id, arm)")
    conn.execute("""CREATE TABLE IF NOT EXISTS preferences (
        id TEXT PRIMARY KEY, created_at TEXT, session_id TEXT, turn_index INTEGER, winner TEXT, loser TEXT, judge TEXT,
        reason TEXT, published INTEGER DEFAULT 0)""")
    return conn


# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Settings
# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
def settings() -> dict:
    with _db() as conn:
        rows = {r["key"]: json.loads(r["value"]) for r in conn.execute("SELECT key, value FROM app_settings")}
    out = {**DEFAULTS, **{k: v for k, v in rows.items() if k in DEFAULTS}}
    from kartify import patterns
    if out["default_pattern"] not in patterns.PATTERNS:
        out["default_pattern"] = DEFAULTS["default_pattern"]
    out["shadow_patterns"] = [p for p in out["shadow_patterns"] if p in patterns.PATTERNS]
    return out


def save_settings(**changes) -> dict:
    unknown = set(changes) - set(DEFAULTS)
    if unknown:
        raise KeyError(f"unknown settings: {sorted(unknown)}")
    with _LOCK, _db() as conn:
        for k, v in changes.items():
            conn.execute("INSERT INTO app_settings VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                         (k, json.dumps(v)))
    return settings()


def params_for(pattern_id: str, st: dict | None = None) -> dict:
    from kartify import patterns
    st = st or settings()
    return {**patterns.PATTERNS[pattern_id].params, **(st["pattern_params"].get(pattern_id) or {})}


# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
# A/B experiments: fixed split, canary ramp, Thompson-sampling bandit
# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
def _exp_row(r: sqlite3.Row) -> dict:
    d = dict(r)
    d["ramp"] = json.loads(d.get("ramp") or "[]")
    d["auto_rollback"] = bool(d["auto_rollback"])
    return d


def experiments_list(include_published: bool = True) -> list[dict]:
    q = "SELECT * FROM ab_experiments" + ("" if include_published else " WHERE source != 'published'")
    with _db() as conn:
        return [_exp_row(r) for r in conn.execute(q + " ORDER BY created_at DESC")]


def experiment(experiment_id: str) -> dict | None:
    with _db() as conn:
        r = conn.execute("SELECT * FROM ab_experiments WHERE experiment_id=?", (experiment_id,)).fetchone()
    return _exp_row(r) if r else None


def running_experiment() -> dict | None:
    with _db() as conn:
        r = conn.execute("SELECT * FROM ab_experiments WHERE status='running' AND source != 'published' "
                         "ORDER BY created_at DESC LIMIT 1").fetchone()
    return _exp_row(r) if r else None


def create_experiment(name: str, control: str, treatment: str, traffic_pct: float = 10, allocation: str = "canary",
                      primary_metric: str = "passed", min_samples: int = 30, auto_rollback: bool = True,
                      rollback_drop: float = 0.15, notes: str = "") -> dict:
    """Only one experiment runs at a time: starting one pauses the others."""
    from kartify import patterns
    if control not in patterns.PATTERNS or treatment not in patterns.PATTERNS or control == treatment:
        raise ValueError("pick two different workflow patterns")
    if allocation not in ("fixed", "canary", "bandit"):
        raise ValueError("allocation is fixed, canary or bandit")
    eid = "AB-" + uuid.uuid4().hex[:6].upper()
    now = _now()
    ramp = [{"at": now, "pct": float(traffic_pct), "why": "started"}]
    with _LOCK, _db() as conn:
        conn.execute("UPDATE ab_experiments SET status='paused', updated_at=? WHERE status='running' AND source != 'published'", (now,))
        conn.execute("INSERT INTO ab_experiments VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                     (eid, name or f"{control} vs {treatment}", control, treatment, float(traffic_pct), allocation, "running",
                      primary_metric, int(min_samples), int(auto_rollback), float(rollback_drop), json.dumps(ramp), now, now,
                      notes, "local"))
    return experiment(eid)


def update_experiment(experiment_id: str, *, status: str | None = None, traffic_pct: float | None = None,
                      why: str = "admin") -> dict:
    exp = experiment(experiment_id)
    if not exp:
        raise KeyError(experiment_id)
    if exp["source"] == "published":
        raise PermissionError("published experiments are read-only")
    now = _now()
    ramp = exp["ramp"]
    with _LOCK, _db() as conn:
        if status == "running":
            conn.execute("UPDATE ab_experiments SET status='paused', updated_at=? WHERE status='running' AND experiment_id != ? "
                         "AND source != 'published'", (now, experiment_id))
        if traffic_pct is not None and float(traffic_pct) != exp["traffic_pct"]:
            ramp = ramp + [{"at": now, "pct": float(traffic_pct), "why": why}]
        conn.execute("UPDATE ab_experiments SET status=?, traffic_pct=?, ramp=?, updated_at=? WHERE experiment_id=?",
                     (status or exp["status"], float(traffic_pct if traffic_pct is not None else exp["traffic_pct"]),
                      json.dumps(ramp), now, experiment_id))
    return experiment(experiment_id)


def next_canary_step(pct: float) -> float:
    return next((s for s in CANARY_STEPS if s > pct), 100)


def _bucket(session_id: str, experiment_id: str) -> float:
    """A stable number in [0, 100) per session: the same session always lands in the same arm."""
    h = hashlib.sha256(f"{experiment_id}:{session_id}".encode()).hexdigest()
    return int(h[:8], 16) / 0xFFFFFFFF * 100


def treatment_share(exp: dict) -> float:
    """% of new sessions that get the treatment now. Bandit: Thompson sampling on the primary metric's pass rate."""
    if exp["allocation"] != "bandit":
        return exp["traffic_pct"]
    s = arm_summary(exp["experiment_id"])
    a, b = s.get("A", {}), s.get("B", {})
    if a.get("n", 0) + b.get("n", 0) < 10:                     # warm-up: split evenly
        return 50.0
    rng = random.Random(len(a) * 7919 + a.get("n", 0) * 31 + b.get("n", 0))
    wins = sum(rng.betavariate(1 + b.get("successes", 0), 1 + b.get("n", 0) - b.get("successes", 0)) >
               rng.betavariate(1 + a.get("successes", 0), 1 + a.get("n", 0) - a.get("successes", 0)) for _ in range(2000))
    return round(min(95.0, max(5.0, 100 * wins / 2000)), 1)     # always keep 5% exploration on both sides


def assign(session_id: str) -> dict:
    """The workflow a new chat session uses: the running experiment's arm, or the admin's default pattern."""
    st = settings()
    exp = running_experiment()
    if not exp:
        return {"pattern": st["default_pattern"], "arm": "", "experiment_id": "", "why": "default pattern (Admin)"}
    with _db() as conn:
        r = conn.execute("SELECT * FROM ab_assignments WHERE session_id=? AND experiment_id=?",
                         (session_id, exp["experiment_id"])).fetchone()
    if r:
        return {"pattern": r["pattern"], "arm": r["arm"], "experiment_id": exp["experiment_id"], "why": "sticky assignment"}
    bucket = _bucket(session_id, exp["experiment_id"])
    share = treatment_share(exp)
    arm = "B" if bucket < share else "A"
    pattern = exp["treatment"] if arm == "B" else exp["control"]
    with _LOCK, _db() as conn:
        conn.execute("INSERT OR IGNORE INTO ab_assignments VALUES (?,?,?,?,?,?)",
                     (session_id, exp["experiment_id"], arm, pattern, _now(), round(bucket, 3)))
    return {"pattern": pattern, "arm": arm, "experiment_id": exp["experiment_id"],
            "why": f"A/B {exp['experiment_id']}: bucket {bucket:.1f} {'<' if arm == 'B' else '≥'} treatment share {share:.0f}%"}


def assignments(experiment_id: str) -> dict:
    with _db() as conn:
        rows = conn.execute("SELECT arm, COUNT(*) n FROM ab_assignments WHERE experiment_id=? GROUP BY arm", (experiment_id,))
        return {r["arm"]: r["n"] for r in rows}


# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Pattern runs (every workflow run on a turn, with its scores)
# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
def cost_usd(input_tokens: int, output_tokens: int) -> float:
    """An estimate at the configured per-million prices (defaults: gpt-4o-mini). The Codex route is a subscription, so
    this is a token-equivalent cost there."""
    return round(input_tokens / 1e6 * C.PRICE_IN_PER_M + output_tokens / 1e6 * C.PRICE_OUT_PER_M, 6)


def record_run(*, session_id: str, turn_index: int, turn_run_id: str, source: str, customer_id: str, order_id: str,
               query: str, intent: str, decision: str, pattern: str, role: str, result: dict, arm: str = "",
               experiment_id: str = "", outcome: str = "") -> str:
    """`result` is a patterns.run() result (or the graph's critique-loop result in the same shape). `outcome` is what the
    customer got for the primary run (answered, or handed over when the output guard blocked a draft that passed)."""
    rid = uuid.uuid4().hex[:12]
    last = (result.get("drafts") or [None])[-1]
    crit = result.get("crit") or {}
    tot = result.get("totals") or {}
    row = (rid, _now(), session_id, turn_index, turn_run_id, source, customer_id, order_id, query[:800], intent, decision,
           pattern, role, arm, experiment_id, (result.get("draft") or {}).get("reply", ""), int(bool(crit.get("passed"))),
           float(last["score"]) if last else None, quality(crit, last), crit.get("groundedness"), crit.get("precision"),
           crit.get("completeness"), int(bool(crit.get("policy_ok"))) if crit else None,
           len(crit.get("det_issues") or []), result.get("latency_s"), tot.get("llm_calls"), tot.get("input_tokens"),
           tot.get("output_tokens"), cost_usd(tot.get("input_tokens", 0), tot.get("output_tokens", 0)),
           result.get("revisions", 0), json.dumps(result.get("steps") or [], default=str)[:20000], result.get("error", ""),
           None, 0, 0, outcome)
    with _LOCK, _db() as conn:
        conn.execute("INSERT INTO pattern_runs VALUES (" + ",".join("?" * len(row)) + ")", row)
    if role in ("primary", "ab") and experiment_id:
        check_guardrail(experiment_id)
    return rid


def quality(crit: dict, last: dict | None) -> float | None:
    """0-1: the mean of the critic's three scores, zero if policy is broken, minus 0.1 per code-verifier issue."""
    if not crit or "groundedness" not in crit:
        return None
    q = (crit["groundedness"] + crit["precision"] + crit["completeness"]) / 3
    if not crit.get("policy_ok", True):
        q = 0.0
    q -= 0.1 * len(crit.get("det_issues") or (last or {}).get("det_issues") or [])
    return round(max(0.0, min(1.0, q)), 4)


def set_thumbs(session_id: str, turn_index: int, up: bool):
    with _LOCK, _db() as conn:
        conn.execute("UPDATE pattern_runs SET thumbs=? WHERE session_id=? AND turn_index=? AND role IN ('primary','ab')",
                     (int(up), session_id, turn_index))


def prefer(session_id: str, turn_index: int, winner: str, losers: list[str], judge: str = "human", reason: str = ""):
    with _LOCK, _db() as conn:
        for loser in losers:
            conn.execute("INSERT INTO preferences VALUES (?,?,?,?,?,?,?,?,0)",
                         (uuid.uuid4().hex[:12], _now(), session_id, turn_index, winner, loser, judge, reason[:500]))
        conn.execute("UPDATE pattern_runs SET preferred=1 WHERE session_id=? AND turn_index=? AND pattern=?",
                     (session_id, turn_index, winner))


def runs(*, roles: tuple | None = None, experiment_id: str | None = None, session_id: str | None = None,
         include_published: bool = True, limit: int = 5000) -> list[dict]:
    q, args = "SELECT * FROM pattern_runs WHERE 1=1", []
    if roles:
        q += f" AND role IN ({','.join('?' * len(roles))})"
        args += list(roles)
    if experiment_id:
        q += " AND experiment_id=?"
        args.append(experiment_id)
    if session_id:
        q += " AND session_id=?"
        args.append(session_id)
    if not include_published:
        q += " AND published=0"
    with _db() as conn:
        return [dict(r) for r in conn.execute(q + " ORDER BY created_at LIMIT ?", args + [limit])]


def turn_runs(session_id: str, turn_index: int) -> list[dict]:
    with _db() as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM pattern_runs WHERE session_id=? AND turn_index=? ORDER BY "
                                              "CASE role WHEN 'primary' THEN 0 WHEN 'ab' THEN 0 ELSE 1 END, pattern",
                                              (session_id, turn_index))]


def preferences(include_published: bool = True) -> list[dict]:
    with _db() as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM preferences" + ("" if include_published else " WHERE published=0"))]


# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Statistics (pure Python: no scipy import, so the Render instance keeps its memory)
# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
def _phi(z: float) -> float:
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def _mean(x): return sum(x) / len(x) if x else float("nan")


def _var(x):
    m = _mean(x)
    return sum((v - m) ** 2 for v in x) / (len(x) - 1) if len(x) > 1 else float("nan")


def _t_sf(t: float, df: float) -> float:
    """Two-sided p-value of Student's t through the regularised incomplete beta function (continued fraction)."""
    if not math.isfinite(t) or df <= 0:
        return float("nan")
    x = df / (df + t * t)
    return _betainc(df / 2, 0.5, x)


def _betainc(a: float, b: float, x: float) -> float:
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    if x > (a + 1) / (a + b + 2):
        return 1 - _betainc(b, a, 1 - x)
    f, c, d = 1.0, 1.0, 0.0
    for i in range(200):
        m = i // 2
        if i == 0:
            num = 1.0
        elif i % 2 == 0:
            num = m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m))
        else:
            num = -((a + m) * (a + b + m) * x) / ((a + 2 * m) * (a + 2 * m + 1))
        d = 1 + num * d
        d = 1 / (d if abs(d) > 1e-30 else 1e-30)
        c = 1 + num / (c if abs(c) > 1e-30 else 1e-30)
        f *= c * d
        if abs(1 - c * d) < 1e-10:
            break
    return math.exp(lbeta) * (f - 1) / a


def two_proportions(sa: int, na: int, sb: int, nb: int) -> dict:
    """Two-proportion z-test, the 95% CI of B-A, Bayesian P(B>A) with Beta(1,1) priors and B's expected loss."""
    if not na or not nb:
        return {"ok": False}
    pa, pb = sa / na, sb / nb
    p = (sa + sb) / (na + nb)
    se0 = math.sqrt(p * (1 - p) * (1 / na + 1 / nb)) or 1e-9
    z = (pb - pa) / se0
    se = math.sqrt(pa * (1 - pa) / na + pb * (1 - pb) / nb) or 1e-9
    rng = random.Random(sa * 1009 + na * 17 + sb * 7 + nb)
    draws = [(rng.betavariate(1 + sb, 1 + nb - sb), rng.betavariate(1 + sa, 1 + na - sa)) for _ in range(4000)]
    return {"ok": True, "a": pa, "b": pb, "diff": pb - pa, "lift": (pb - pa) / pa if pa else float("nan"),
            "z": z, "p": 2 * (1 - _phi(abs(z))), "ci": (pb - pa - 1.96 * se, pb - pa + 1.96 * se),
            "p_b_better": sum(b > a for b, a in draws) / len(draws),
            "expected_loss_b": sum(max(a - b, 0) for b, a in draws) / len(draws)}


def welch(a: list[float], b: list[float]) -> dict:
    """Welch's t-test for two means, with the 95% CI of B-A and a bootstrap CI that does not assume normal data."""
    a, b = [x for x in a if x is not None], [x for x in b if x is not None]
    if len(a) < 2 or len(b) < 2:
        return {"ok": False}
    ma, mb, va, vb = _mean(a), _mean(b), _var(a), _var(b)
    se = math.sqrt(va / len(a) + vb / len(b)) or 1e-9
    t = (mb - ma) / se
    df = (va / len(a) + vb / len(b)) ** 2 / ((va / len(a)) ** 2 / (len(a) - 1) + (vb / len(b)) ** 2 / (len(b) - 1) or 1e-9)
    rng = random.Random(len(a) * 131 + len(b))
    boots = sorted(_mean(rng.choices(b, k=len(b))) - _mean(rng.choices(a, k=len(a))) for _ in range(2000))
    tcrit = 1.96 if df > 60 else {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 10: 2.23, 20: 2.09, 30: 2.04}.get(
        min((k for k in (1, 2, 3, 4, 5, 10, 20, 30) if k >= df), default=30), 2.0)
    return {"ok": True, "a": ma, "b": mb, "diff": mb - ma, "t": t, "df": df, "p": _t_sf(t, df),
            "ci": (mb - ma - tcrit * se, mb - ma + tcrit * se), "boot_ci": (boots[50], boots[1949]),
            "effect_d": (mb - ma) / math.sqrt((va + vb) / 2) if (va + vb) > 0 else 0.0}


def srm(na: int, nb: int, expected_b_pct: float) -> dict:
    """Sample-ratio mismatch: a chi-square test of the observed split against the configured one (1 df)."""
    n = na + nb
    if n < 20 or not 0 < expected_b_pct < 100:
        return {"ok": False}
    eb, ea = n * expected_b_pct / 100, n * (1 - expected_b_pct / 100)
    chi = (na - ea) ** 2 / ea + (nb - eb) ** 2 / eb
    return {"ok": True, "chi2": chi, "p": math.erfc(math.sqrt(chi / 2)), "observed_b_pct": 100 * nb / n}


def sample_size(p_base: float, mde_abs: float, alpha: float = 0.05, power: float = 0.8, share_b: float = 0.5) -> int:
    """Sessions needed IN TOTAL to detect an absolute change `mde_abs` in a rate, at this split."""
    if not 0 < p_base < 1 or mde_abs <= 0:
        return 0
    za, zb = 1.959964 if alpha == 0.05 else abs(_inv_phi(alpha / 2)), abs(_inv_phi(1 - power))
    p2 = min(0.999, max(0.001, p_base + mde_abs))
    var = p_base * (1 - p_base) / (1 - share_b) + p2 * (1 - p2) / share_b
    return int(math.ceil((za + zb) ** 2 * var / mde_abs ** 2))


def _inv_phi(p: float) -> float:
    lo, hi = -10.0, 10.0
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if _phi(mid) < p else (lo, mid)
    return (lo + hi) / 2


def arm_summary(experiment_id: str) -> dict:
    """Per arm: n turns, successes on the experiment's primary metric, and the raw lists the tests need."""
    exp = experiment(experiment_id)
    rows = runs(roles=("primary", "ab"), experiment_id=experiment_id)
    out: dict = {}
    for arm in ("A", "B"):
        rs = [r for r in rows if r["arm"] == arm]
        metric = (exp or {}).get("primary_metric", "passed")
        ok = [1 if (r["passed"] if metric == "passed" else (r["quality"] or 0) >= 0.8) else 0 for r in rs]
        out[arm] = {"n": len(rs), "successes": sum(ok), "quality": [r["quality"] for r in rs],
                    "latency": [r["latency_s"] for r in rs], "cost": [r["cost_usd"] for r in rs],
                    "calls": [r["llm_calls"] for r in rs], "sessions": len({r["session_id"] for r in rs}),
                    "thumbs": [r["thumbs"] for r in rs if r["thumbs"] is not None]}
    return out


def analyse(experiment_id: str) -> dict:
    """Everything the A/B tab shows: tests, SRM, power, and a recommendation."""
    exp = experiment(experiment_id)
    s = arm_summary(experiment_id)
    a, b = s["A"], s["B"]
    prop = two_proportions(a["successes"], a["n"], b["successes"], b["n"])
    q, lat, cost = welch(a["quality"], b["quality"]), welch(a["latency"], b["latency"]), welch(a["cost"], b["cost"])
    asg = assignments(experiment_id)
    srm_res = srm(asg.get("A", 0), asg.get("B", 0), exp["traffic_pct"]) if exp and exp["allocation"] != "bandit" else {"ok": False}
    base = prop["a"] if prop.get("ok") else 0.7
    need = sample_size(min(0.95, max(0.05, base)), 0.10, share_b=max(0.05, min(0.95, (exp or {}).get("traffic_pct", 50) / 100)))
    rec, why = "keep running", []
    n_min = (exp or {}).get("min_samples", 30)
    if a["n"] < n_min or b["n"] < n_min:
        why.append(f"each arm needs {n_min} turns (A has {a['n']}, B has {b['n']})")
    elif prop.get("ok") and prop["p"] < 0.05 and prop["diff"] > 0:
        rec = "ship B"
        why.append(f"B's {(exp or {}).get('primary_metric', 'passed')} rate is higher (p={prop['p']:.3f})")
    elif prop.get("ok") and prop["p"] < 0.05 and prop["diff"] < 0:
        rec = "roll back B"
        why.append(f"B is worse (p={prop['p']:.3f})")
    elif prop.get("ok") and prop["p_b_better"] > 0.95:
        rec = "lean B"
        why.append(f"P(B better) = {prop['p_b_better']:.0%}, but not yet significant")
    else:
        why.append("no significant difference yet")
    if srm_res.get("ok") and srm_res["p"] < 0.01:
        why.append(f"⚠ sample-ratio mismatch (p={srm_res['p']:.4f}): check the assignment before trusting results")
    return {"experiment": exp, "arms": s, "proportion": prop, "quality": q, "latency": lat, "cost": cost, "srm": srm_res,
            "assignments": asg, "sample_size_10pt": need, "recommendation": rec, "why": why,
            "treatment_share_now": treatment_share(exp) if exp else 0}


def check_guardrail(experiment_id: str) -> str | None:
    """Canary auto-rollback: once both arms have min_samples, cut the treatment to 0% if its quality is lower than the
    control's by more than `rollback_drop` and the drop is significant (one-sided p < 0.1)."""
    exp = experiment(experiment_id)
    if not exp or exp["status"] != "running" or not exp["auto_rollback"] or exp["source"] == "published":
        return None
    s = arm_summary(experiment_id)
    if min(s["A"]["n"], s["B"]["n"]) < exp["min_samples"]:
        return None
    w = welch(s["A"]["quality"], s["B"]["quality"])
    if w.get("ok") and w["diff"] < -exp["rollback_drop"] and w["p"] / 2 < 0.1:
        why = f"auto-rollback: B quality {w['b']:.2f} vs A {w['a']:.2f} (drop {-w['diff']:.2f}, p={w['p'] / 2:.3f})"
        update_experiment(experiment_id, status="rolled_back", traffic_pct=0, why=why)
        return why
    return None


def leaderboard(include_published: bool = True, roles: tuple | None = None) -> list[dict]:
    """Per pattern over all runs: volume, pass rate, quality, latency, calls, tokens, cost."""
    rows = runs(include_published=include_published, roles=roles)
    out = []
    for p in sorted({r["pattern"] for r in rows}):
        rs = [r for r in rows if r["pattern"] == p and not r["error"]]
        if not rs:
            continue
        lat = sorted(r["latency_s"] or 0 for r in rs)
        qs = [r["quality"] for r in rs if r["quality"] is not None]
        out.append({"pattern": p, "runs": len(rs), "pass_rate": _mean([r["passed"] for r in rs]),
                    "quality": _mean(qs) if qs else None, "latency_p50": lat[len(lat) // 2],
                    "latency_p95": lat[min(len(lat) - 1, int(len(lat) * 0.95))],
                    "llm_calls": _mean([r["llm_calls"] or 0 for r in rs]),
                    "tokens": _mean([(r["input_tokens"] or 0) + (r["output_tokens"] or 0) for r in rs]),
                    "cost_per_turn": _mean([r["cost_usd"] or 0 for r in rs]),
                    "errors": sum(1 for r in rows if r["pattern"] == p and r["error"])})
    return out


def elo(include_published: bool = True, k: float = 24) -> list[dict]:
    """Elo ratings from pairwise preferences (human clicks and LLM pairwise judgements), replayed in time order."""
    prefs = sorted(preferences(include_published), key=lambda r: r["created_at"])
    rating: dict = {}
    games: dict = {}
    for p in prefs:
        ra, rb = rating.setdefault(p["winner"], 1000.0), rating.setdefault(p["loser"], 1000.0)
        ea = 1 / (1 + 10 ** ((rb - ra) / 400))
        rating[p["winner"]], rating[p["loser"]] = ra + k * (1 - ea), rb - k * (1 - ea)
        for x, w in ((p["winner"], 1), (p["loser"], 0)):
            g = games.setdefault(x, [0, 0])
            g[0] += 1
            g[1] += w
    return sorted([{"pattern": p, "elo": round(r), "comparisons": games[p][0], "wins": games[p][1]}
                   for p, r in rating.items()], key=lambda d: -d["elo"])


# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Publishing: results run locally, committed to the repo, loaded by a deployment that cannot run them
# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
def export_published(out_dir: Path = PUBLISHED, experiment_ids: list[str] | None = None) -> dict:
    """Write this database's local A/B experiments, pattern runs and preferences to experiments/published/."""
    out_dir.mkdir(parents=True, exist_ok=True)
    exps = [e for e in experiments_list(include_published=False) if not experiment_ids or e["experiment_id"] in experiment_ids]
    from kartify import patterns
    patterns._mem_db().close()
    with _db() as conn:
        pr = [dict(r) for r in conn.execute("SELECT * FROM pattern_runs WHERE published=0")]
        prefs = [dict(r) for r in conn.execute("SELECT * FROM preferences WHERE published=0")]
        asg = [dict(r) for r in conn.execute("SELECT * FROM ab_assignments")]
        mem = [dict(r) for r in conn.execute("SELECT * FROM pattern_memory WHERE source != 'published'")]
    ids = {e["experiment_id"] for e in exps}
    asg = [a for a in asg if a["experiment_id"] in ids]
    data = {"exported_at": _now(), "experiments": exps, "assignments": asg, "pattern_runs": pr, "preferences": prefs,
            "pattern_memory": mem}
    (out_dir / "experiments.json").write_text(json.dumps(data, indent=0, default=str))
    return {k: len(v) for k, v in data.items() if isinstance(v, list)}


def load_published(src: Path = PUBLISHED) -> dict:
    """Insert experiments/published/experiments.json once (idempotent: same ids), marked published and read-only."""
    f = src / "experiments.json"
    if not f.exists():
        return {}
    data = json.loads(f.read_text())
    n = {"experiments": 0, "pattern_runs": 0, "preferences": 0, "pattern_memory": 0}
    from kartify import patterns
    patterns._mem_db().close()
    with _LOCK, _db() as conn:
        for e in data.get("experiments", []):
            e = {**e, "ramp": json.dumps(e.get("ramp") or []), "auto_rollback": int(bool(e.get("auto_rollback"))),
                 "source": "published", "status": "finished" if e.get("status") == "running" else e.get("status")}
            cols = [c for c in e if c in _cols(conn, "ab_experiments")]
            n["experiments"] += conn.execute(f"INSERT OR IGNORE INTO ab_experiments ({','.join(cols)}) VALUES "
                                             f"({','.join('?' * len(cols))})", [e[c] for c in cols]).rowcount
        for a in data.get("assignments", []):
            cols = [c for c in a if c in _cols(conn, "ab_assignments")]
            conn.execute(f"INSERT OR IGNORE INTO ab_assignments ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                         [a[c] for c in cols])
        for table, key in (("pattern_runs", "pattern_runs"), ("preferences", "preferences"), ("pattern_memory", "pattern_memory")):
            allowed = _cols(conn, table)
            for r in data.get(key, []):
                r = {**r, "published": 1} if table != "pattern_memory" else {**r, "source": "published"}
                cols = [c for c in r if c in allowed]
                n[key] += conn.execute(f"INSERT OR IGNORE INTO {table} ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                                       [r[c] for c in cols]).rowcount
    return n


_PUBLISHED_DONE = False


def ensure_published() -> None:
    """Load experiments/published/ into this database once per process (a no-op when there is nothing new)."""
    global _PUBLISHED_DONE
    if _PUBLISHED_DONE:
        return
    _PUBLISHED_DONE = True
    try:
        n = load_published()
        if any(n.values()):
            from kartify.logging_setup import get_logger
            get_logger("kartify.experiments").info("published experiment data loaded: %s", n)
    except Exception as exc:                          # a broken file must not take the app down
        from kartify.logging_setup import get_logger
        get_logger("kartify.experiments").warning("could not load published experiments: %s", exc)


def _cols(conn, table: str) -> set:
    return {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}
