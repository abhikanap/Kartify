"""Build the workflow-pattern pages: docs/patterns/index.html and one page per pattern.

    .venv/bin/python docs/capture_pattern_atlas.py      # real runs (needs a model), writes docs/patterns/atlas.json
    .venv/bin/python docs/build_pattern_docs.py         # the pages (no model needed; atlas.json is committed)

Each pattern page has: the idea and where it comes from, an interactive flow (click a node), replays of real runs on
every golden question with filters (question, intent, result, cold/warm memory, text), every step's detail (thought
graphs, expert views, debate positions, briefs, lessons, skills, SOPs), every graded draft, every model call with its
prompt and response, a results table, the learned memory, the code, the prompts and schemas, and what the published
A/B, shadow and judge experiments say. The index compares all patterns on every question.

The build fails when a recorded step has no node in the pattern's flow (docs/pattern_specs.py), so the diagrams cannot
drift from the code.
"""
from __future__ import annotations

import html
import inspect
import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "docs"))

from kartify import patterns, prompts as P  # noqa: E402
from pattern_specs import ALIAS, DOCS, FLOWS, PROMPTS, SCHEMA_OF  # noqa: E402

OUT_DIR = ROOT / "docs" / "patterns"
ATLAS = OUT_DIR / "atlas.json"
PUBLISHED = ROOT / "experiments" / "published" / "experiments.json"
KIT = ROOT / "tools"
E = html.escape
X_STRETCH = 1.32
KIND_COLOR = {"input": "#0E7490", "llm": "#7C3AED", "grade": "#B4322A", "code": "#334155", "memory": "#0B8A6F", "out": "#16A34A"}
KIND_LABEL = {"input": "input", "llm": "LLM", "grade": "grader", "code": "code", "memory": "memory", "out": "output"}
NODE_PROMPT = [(r"^responder$", "kartify-responder"), (r"^(writer|aggregator|judge-writer|aggregate|path#\d+)$", "kartify-writer"),
               (r"^critic$", "kartify-critic"), (r"^reviser$", "kartify-reviser"), (r"^researcher$", "kartify-researcher"),
               (r"^expert\.", "kartify-expert"), (r"^(advocate|guardian)$", "kartify-debater"), (r"^generate$", "kartify-thoughts"),
               (r"^score \+ merge$", "kartify-thought-scorer"), (r"^reflect$", "kartify-reflector"),
               (r"^add skill$", "kartify-skill-abstractor"), (r"^build SOP$", "kartify-sop-builder")]


# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
# data
# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
def node_for(pid: str, step_name: str) -> str | None:
    nodes = FLOWS[pid]["nodes"]
    if step_name in nodes:
        return step_name
    base = re.sub(r"#\d+$", "", step_name)
    if base in nodes:
        return base
    return ALIAS.get(base) if ALIAS.get(base) in nodes else None


def prompt_for(node: str) -> str | None:
    return next((p for rx, p in NODE_PROMPT if re.search(rx, node)), None)


def check_flows(atlas: dict):
    missing = sorted({(r["pattern"], s["name"]) for r in atlas["runs"] for s in r["steps"] if not node_for(r["pattern"], s["name"])})
    if missing:
        raise SystemExit(f"steps with no node in docs/pattern_specs.py FLOWS: {missing}")
    for pid, f in FLOWS.items():
        for a, b, *_ in f["edges"]:
            assert a in f["nodes"] and b in f["nodes"], (pid, a, b)
    assert set(FLOWS) == set(patterns.ORDER) == set(DOCS) == set(PROMPTS), "every pattern needs a flow, docs and prompts"


def _median(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 2) if xs else None


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 3) if xs else None


def stats(runs: list[dict]) -> dict:
    ok = [r for r in runs if not r["error"]]
    return {"n": len(runs), "pass_rate": _mean([1.0 if r["passed"] else 0.0 for r in ok]), "quality": _mean([r["quality"] for r in ok]),
            "latency_p50": _median([r["latency_s"] for r in ok]), "calls": _mean([r["llm_calls"] for r in ok]),
            "tokens": _mean([r["tin"] + r["tout"] for r in ok]), "cost_1k": round((_mean([r["cost_usd"] for r in ok]) or 0) * 1000, 3),
            "errors": len(runs) - len(ok)}


def published_for(pid: str, pub: dict) -> dict:
    runs = [r for r in pub.get("pattern_runs", []) if r["pattern"] == pid]
    roles = {}
    for r in runs:
        d = roles.setdefault(r["role"], {"n": 0, "passed": 0, "quality": []})
        d["n"] += 1
        d["passed"] += int(bool(r["passed"]))
        if r["quality"] is not None:
            d["quality"].append(r["quality"])
    roles = {k: {"n": v["n"], "pass_rate": round(v["passed"] / v["n"], 3), "quality": _mean(v["quality"])} for k, v in roles.items()}
    prefs = [p for p in pub.get("preferences", []) if pid in (p["winner"], p["loser"])]
    exps = [{"name": e["name"], "role": "control" if e["control"] == pid else "treatment", "other": e["treatment"] if e["control"] == pid
             else e["control"], "allocation": e["allocation"], "status": e["status"], "traffic_pct": e["traffic_pct"]}
            for e in pub.get("experiments", []) if pid in (e["control"], e["treatment"])]
    return {"roles": roles, "wins": sum(p["winner"] == pid for p in prefs), "losses": sum(p["loser"] == pid for p in prefs),
            "prefs": [{"winner": p["winner"], "loser": p["loser"], "judge": p["judge"], "reason": p["reason"]} for p in prefs][:12],
            "experiments": exps, "exported_at": pub.get("exported_at", "")}


def trim_case(c: dict) -> dict:
    turn = c["turn"]
    steps = [{**s, "calls": [{**k, "prompt": k["prompt"][-2500:], "response": k["response"][:1500]} for k in s["calls"]]}
             for s in turn["steps"]]
    return {k: c.get(k) for k in ("id", "title", "customer", "order", "question", "intent", "decision", "composed", "evidence")} | {
        "outcome": turn["outcome"], "graph_reply": turn["reply"], "graph_secs": turn["secs"], "pre": steps}


def flow_svg(pid: str) -> str:
    f = FLOWS[pid]
    nodes = {k: (v[0], v[1], round(v[2] * X_STRETCH), v[3], v[4]) for k, v in f["nodes"].items()}   # room for edge labels
    W, H = 168, 56
    xs = [v[2] for v in nodes.values()]
    ys = [v[3] for v in nodes.values()]
    x0, y0, x1, y1 = min(xs) - W / 2 - 20, min(ys) - H / 2 - 34, max(xs) + W / 2 + 20, max(ys) + H / 2 + 24

    def clip(cx, cy, tx, ty):
        dx, dy = tx - cx, ty - cy
        if dx == 0 and dy == 0:
            return cx, cy
        s = min((W / 2 + 4) / abs(dx) if dx else 1e9, (H / 2 + 4) / abs(dy) if dy else 1e9)
        return cx + dx * s, cy + dy * s

    parts = [f'<svg class="flow" viewBox="{x0:.0f} {y0:.0f} {x1 - x0:.0f} {y1 - y0:.0f}" role="img" '
             f'aria-label="{E(patterns.PATTERNS[pid].name)}: {len(nodes)} nodes and {len(f["edges"])} edges">'
             '<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
             '<path d="M0 0L10 5L0 10z" fill="currentColor"/></marker></defs>']
    for i, (a, b, label, bend) in enumerate(f["edges"]):
        ax, ay, bx, by = nodes[a][2], nodes[a][3], nodes[b][2], nodes[b][3]
        mx, my = (ax + bx) / 2, (ay + by) / 2
        L = max(1.0, ((bx - ax) ** 2 + (by - ay) ** 2) ** 0.5)
        cx, cy = mx - (by - ay) / L * bend, my + (bx - ax) / L * bend
        sx, sy = clip(ax, ay, cx, cy)
        ex, ey = clip(bx, by, cx, cy)
        d = f"M{sx:.1f} {sy:.1f} Q{cx:.1f} {cy:.1f} {ex:.1f} {ey:.1f}"
        lx, ly = 0.25 * sx + 0.5 * cx + 0.25 * ex, 0.25 * sy + 0.5 * cy + 0.25 * ey
        parts.append(f'<path class="edge" id="e{i}" data-s="{E(a)}" data-d="{E(b)}" d="{d}" marker-end="url(#ah)">'
                     f'<title>{E(a)} → {E(b)}{": " + E(label) if label else ""}</title></path>')
        if label:
            parts.append(f'<text class="el" x="{lx:.0f}" y="{ly - 5:.0f}" text-anchor="middle">{E(label)}</text>')
    for nid, (label, kind, x, y, _what) in nodes.items():
        col = KIND_COLOR[kind]
        if kind == "memory" and nid == "memory":
            shape = (f'<path d="M{x - W / 2} {y - H / 2 + 8} a{W / 2} 8 0 0 0 {W} 0 v{H - 16} a{W / 2} 8 0 0 1 {-W} 0 z '
                     f'M{x - W / 2} {y - H / 2 + 8} a{W / 2} 8 0 0 1 {W} 0" style="--c:{col}"/>')
        else:
            rx = 27 if kind == "out" else 12
            shape = f'<rect x="{x - W / 2}" y="{y - H / 2}" width="{W}" height="{H}" rx="{rx}" style="--c:{col}"/>'
        parts.append(f'<g class="node" data-n="{E(nid)}" tabindex="0" style="--c:{col}">{shape}'
                     f'<text x="{x}" y="{y - 2}" text-anchor="middle" class="nt">{E(label)}</text>'
                     f'<text x="{x}" y="{y + 16}" text-anchor="middle" class="nk">{KIND_LABEL[kind]}</text></g>')
    parts.append('<circle class="dot" r="7" cx="-50" cy="-50"/></svg>')
    return "".join(parts)


def pipeline_svg() -> str:
    """Where `compose` sits in the Kartify graph (for the index page)."""
    steps = [("input_guard", "input guard", "#0E7490"), ("router", "router", "#7C3AED"), ("specialists", "specialists", "#0B8A6F"),
             ("compose", "compose: the pattern", "#EA580C"), ("guard", "guard", "#0E7490"), ("finalize", "finalize", "#334155")]
    out = ['<svg class="pipe" viewBox="0 0 1180 170" role="img" aria-label="The Kartify graph with the compose node">'
           '<defs><marker id="ah2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
           '<path d="M0 0L10 5L0 10z" fill="currentColor"/></marker></defs>']
    for i, (_, label, col) in enumerate(steps):
        x = 20 + i * 192
        w = 170 if i != 3 else 176
        out.append(f'<g class="pn{" hot" if i == 3 else ""}"><rect x="{x}" y="50" width="{w}" height="56" rx="12" style="--c:{col}"/>'
                   f'<text x="{x + w / 2}" y="83" text-anchor="middle">{E(label)}</text></g>')
        if i < len(steps) - 1:
            out.append(f'<path class="pe" d="M{x + w + 2} 78 L{x + 190} 78" marker-end="url(#ah2)"/>')
    out.append('<path class="pe dash" d="M213 106 C 300 160, 820 160, 1035 108" marker-end="url(#ah2)"/>'
               '<text x="620" y="160" text-anchor="middle" class="pl">privacy · injection · angry customer: handed over or refused before compose</text>'
               '<text x="680" y="34" text-anchor="middle" class="pl">every pattern gets the same evidence pack and the same grader</text></svg>')
    return "".join(out)


def css() -> str:
    import build_workflow_doc as W                     # one look for every generated doc
    t = W.TEMPLATE
    base = t[t.index("{lu_css}") + len("{lu_css}"):t.index("</style>")].replace("{{", "{").replace("}}", "}")
    return (KIT / "living-ui.css").read_text(encoding="utf-8") + base + EXTRA_CSS


def sig_js() -> str:
    s = (ROOT / "tools" / "deckshell.js").read_text(encoding="utf-8")
    return s[:s.index("  function mark(")] + "  draw();\n})();"


def src(obj) -> str:
    return inspect.getsource(obj)


# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
# pages
# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
def render(template: str, **kw) -> str:
    for k, v in kw.items():
        template = template.replace("%%" + k.upper() + "%%", v)
    left = re.findall(r"%%[A-Z_]+%%", template)
    assert not left, left
    return template


def nav(active: str) -> str:
    links = "".join(f'<a href="{pid}.html" class="{"on" if pid == active else ""}">{E(patterns.PATTERNS[pid].name.split(" (")[0])}</a>'
                    for pid in patterns.ORDER)
    return (f'<nav class="top"><b><a href="index.html" style="color:inherit;padding:0">🧩 Kartify · workflow patterns</a></b>{links}'
            '<a href="../langgraph_workflow.html">LangGraph ↗</a><button onclick="document.body.classList.toggle(\'light\')">◐</button></nav>')


def page_for(pid: str, atlas: dict, pub: dict, common: dict) -> str:
    p = patterns.PATTERNS[pid]
    doc = DOCS[pid]
    runs = [r for r in atlas["runs"] if r["pattern"] == pid]
    order = {c["id"]: i for i, c in enumerate(atlas["cases"])}
    runs.sort(key=lambda r: (order.get(r["case"], 99), r.get("pass", "")))
    for r in runs:
        for s in r["steps"]:
            s["node"] = node_for(pid, s["name"])
    cases = [trim_case(c) for c in atlas["cases"]]
    compare = {}
    for r in atlas["runs"]:
        if r["pattern"] in ("critique_loop", "single_pass") and r["pattern"] != pid:
            compare.setdefault(r["case"], {})[r["pattern"]] = {"reply": r["reply"], "passed": r["passed"], "quality": r["quality"]}
    mem_kind = {"reflexion": "lesson", "voyager": "skill", "skill_builder": "sop"}.get(pid)
    memory = [m for m in atlas.get("memory", []) if m["kind"] == mem_kind] if mem_kind else []
    prompt_names = PROMPTS[pid]
    data = {"pid": pid, "name": p.name, "learns": p.learns,
            "nodes": {k: {"label": v[0], "kind": v[1], "what": v[4], "prompt": prompt_for(k) if v[1] in ("llm", "grade") else None}
                      for k, v in FLOWS[pid]["nodes"].items()},
            "edges": [[a, b] for a, b, *_ in FLOWS[pid]["edges"]], "runs": runs, "cases": cases, "compare": compare,
            "memory": memory, "prompts": {n: P.REGISTRY[n] for n in prompt_names},
            "schemas": {n: json.dumps(getattr(P, SCHEMA_OF[n]), indent=1) for n in prompt_names},
            "published": published_for(pid, pub), "model": atlas.get("model", ""), "captured": atlas.get("captured_at", "")}
    st_all = stats(runs)
    split = ""
    if p.learns:
        c, w = stats([r for r in runs if r.get("pass") == "cold"]), stats([r for r in runs if r.get("pass") == "warm"])
        split = (f'<div class="card small"><b>Memory makes a difference?</b> cold pass (empty memory): pass rate '
                 f'{_pct(c["pass_rate"])}, quality {_num(c["quality"])}, {_num(c["calls"])} calls, p50 {_num(c["latency_p50"])} s · '
                 f'warm pass (what the cold pass learned): pass rate {_pct(w["pass_rate"])}, quality {_num(w["quality"])}, '
                 f'{_num(w["calls"])} calls, p50 {_num(w["latency_p50"])} s.</div>')
    li = lambda xs: "".join(f"<li>{E(x)}</li>" for x in xs) or "<li class='muted'>-</li>"  # noqa: E731
    knobs = "".join(f"<tr><td><code>{E(k)}</code></td><td>{E(v)}</td></tr>" for k, v in doc["knobs"]) or \
        "<tr><td colspan=2 class='muted'>No settings: the pattern is fixed.</td></tr>"
    defaults = json.dumps(p.params) if p.params else "{}"
    search = ""
    try:
        from kartify import optuna_lab
        if pid in optuna_lab.SEARCH:
            search = E(inspect.getsource(optuna_lab).split("SEARCH = {")[1].split("\n}")[0].strip())
            search = "\n".join(line for line in search.splitlines() if f'"{pid}"' in line)
    except Exception:
        search = ""
    code = src(patterns.IMPL[pid])
    if pid == "self_consistency":
        code = "ANGLES = " + json.dumps(patterns.ANGLES, indent=1) + "\n\n" + code
    i = patterns.ORDER.index(pid)
    prev_id, next_id = patterns.ORDER[i - 1], patterns.ORDER[(i + 1) % len(patterns.ORDER)]
    steps_html = "".join(f"<li>{E(s)}</li>" for s in doc["steps"])
    not_composed = [c for c in cases if not c["composed"]]
    return render(
        PATTERN_TEMPLATE, **common, title=E(p.name), nav=nav(pid), name=E(p.name), family=E(p.family), tagline=E(doc["tagline"]),
        idea=E(p.idea), origin=E(doc["origin"]), intuition=E(doc["intuition"]), steps=steps_html, flow=flow_svg(pid),
        calls=E(p.calls), cost=E(p.cost), best_for=E(p.best_for),
        s_n=str(st_all["n"]), s_pass=_pct(st_all["pass_rate"]), s_quality=_num(st_all["quality"]),
        s_lat=_num(st_all["latency_p50"]), s_calls=_num(st_all["calls"]), s_tokens=f"{(st_all['tokens'] or 0):,.0f}",
        s_cost=f"${st_all['cost_1k']:.2f}", split=split, n_cases=str(len({r['case'] for r in runs})),
        n_skipped=str(len(not_composed)),
        skipped=", ".join(f"<b>{E(c['title'])}</b> ({E(c['outcome'])})" for c in not_composed) or "none",
        strengths=li(doc["strengths"]), weaknesses=li(doc["weaknesses"]), use_when=li(doc["use_when"]),
        avoid_when=li(doc["avoid_when"]), tips=li(doc["tips"]), exercises=li(doc["exercises"]), knobs=knobs,
        defaults=E(defaults), search=search or "(not tuned by Optuna)", code=E(code),
        helpers=E(src(patterns.write) + "\n\n" + src(patterns.grade) + "\n\n" + src(patterns.revise) + "\n\n" + src(patterns.run)),
        learn_display="" if p.learns else "display:none", pid=pid,
        prev=f'<a href="{prev_id}.html">← {E(patterns.PATTERNS[prev_id].name)}</a>',
        next=f'<a href="{next_id}.html">{E(patterns.PATTERNS[next_id].name)} →</a>',
        data=json.dumps(data, default=str).replace("</", "<\\/"))


def _pct(x):
    return "-" if x is None else f"{x:.0%}"


def _num(x):
    return "-" if x is None else (f"{x:.2f}" if isinstance(x, float) and x < 10 else f"{x:.1f}" if isinstance(x, float) else str(x))


def index_page(atlas: dict, pub: dict, common: dict) -> str:
    rows = []
    for pid in patterns.ORDER:
        p = patterns.PATTERNS[pid]
        runs = [r for r in atlas["runs"] if r["pattern"] == pid]
        rows.append({"pid": pid, "name": p.name, "family": p.family.split(" · ")[0], "family_full": p.family, "learns": p.learns,
                     "idea": DOCS[pid]["tagline"], "calls_doc": p.calls, "cost_doc": p.cost, "best_for": p.best_for,
                     "all": stats(runs), "cold": stats([r for r in runs if r.get("pass") in ("cold", "only")]),
                     "warm": stats([r for r in runs if r.get("pass") in ("warm", "only")]),
                     "cells": {r["case"] + "|" + r.get("pass", "only"): {"passed": r["passed"], "q": r["quality"], "s": r["latency_s"],
                                                                         "calls": r["llm_calls"], "err": r["error"][:80]} for r in runs},
                     "pub": published_for(pid, pub)})
    cases = [{k: c.get(k) for k in ("id", "title", "intent", "decision", "composed", "question")} | {"outcome": c["turn"]["outcome"]}
             for c in atlas["cases"]]
    data = {"patterns": rows, "cases": cases, "model": atlas.get("model", ""), "captured": atlas.get("captured_at", "")}
    composed = sum(c["composed"] for c in cases)
    return render(INDEX_TEMPLATE, **common, nav=nav(""), pipeline=pipeline_svg(), n_patterns=str(len(rows)),
                  n_cases=str(len(cases)), n_composed=str(composed), n_runs=str(len(atlas["runs"])),
                  data=json.dumps(data, default=str).replace("</", "<\\/"))


def build():
    if not ATLAS.exists():
        raise SystemExit(f"{ATLAS.relative_to(ROOT)} is missing: run docs/capture_pattern_atlas.py first (needs a model).")
    atlas = json.loads(ATLAS.read_text())
    check_flows(atlas)
    pub = json.loads(PUBLISHED.read_text()) if PUBLISHED.exists() else {}
    common = {"css": css(), "lu_js": (KIT / "living-ui.js").read_text(encoding="utf-8"), "sig_js": sig_js(),
              "model": E(atlas.get("model") or "?"), "captured": E(atlas.get("captured_at", "")[:10])}
    sizes = []
    for pid in patterns.ORDER:
        out = OUT_DIR / f"{pid}.html"
        out.write_text(page_for(pid, atlas, pub, common), encoding="utf-8")
        sizes.append(out.stat().st_size)
    (OUT_DIR / "index.html").write_text(index_page(atlas, pub, common), encoding="utf-8")
    print(f"wrote docs/patterns/index.html + {len(sizes)} pattern pages ({sum(sizes) // 1024} KB) · {len(atlas['runs'])} runs · "
          f"{len(atlas['cases'])} questions · every recorded step mapped to its flow node")


# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
# templates (placeholders are %%NAME%%, so CSS and JS braces need no escaping)
# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
EXTRA_CSS = r"""
nav.top a.on{background:var(--accent);color:#111}
.flow{width:100%;background:var(--panel);border:1px solid var(--line);border-radius:16px;color:#64748b}
.flow .edge{fill:none;stroke:#64748b;stroke-width:2;opacity:.75;transition:all .25s}
.flow .edge.hot{stroke:var(--accent);opacity:1;stroke-width:3.4;color:var(--accent);stroke-dasharray:8 6;animation:dash 1s linear infinite}
.flow .edge.dim,.flow .node.dim,.flow .el.dim{opacity:.2}
.flow .el{fill:var(--muted);font-size:13px;font-style:italic}
.flow .node rect,.flow .node path{fill:var(--panel2);stroke:var(--c);stroke-width:2.4;transition:all .25s}
.flow .node{cursor:pointer}.flow .node:hover rect,.flow .node.sel rect,.flow .node:hover path,.flow .node.sel path{fill:color-mix(in srgb,var(--c) 22%,var(--panel2))}
.flow .node.lit rect,.flow .node.lit path{fill:color-mix(in srgb,var(--c) 45%,var(--panel2));stroke-width:4;filter:drop-shadow(0 0 10px var(--c))}
.flow .node.visited rect,.flow .node.visited path{stroke-width:3.4}
.flow .nt{fill:var(--ink);font-weight:800;font-size:14px}.flow .nk{fill:var(--muted);font-size:10.5px;text-transform:uppercase;letter-spacing:.1em}
.flow .dot{fill:var(--accent);filter:drop-shadow(0 0 6px var(--accent))}
.flowwrap{display:grid;grid-template-columns:minmax(0,2fr) minmax(300px,1fr);gap:16px;align-items:start}
#npanel{position:sticky;top:64px;max-height:calc(100vh - 80px);overflow:auto}
.filters{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:12px 0}
.filters select,.filters input{background:var(--panel2);color:var(--ink);border:1px solid var(--line);border-radius:10px;padding:7px 10px;font:inherit;font-size:14px}
.filters label{font-size:12.5px;color:var(--muted);display:flex;flex-direction:column;gap:3px}
.runlist{display:flex;flex-direction:column;gap:6px;max-height:620px;overflow:auto;padding-right:4px}
.runcard{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:9px 11px;cursor:pointer;font-size:13.5px}
.runcard:hover{border-color:var(--accent)} .runcard.on{border-color:var(--accent);box-shadow:0 0 0 2px color-mix(in srgb,var(--accent) 40%,transparent)}
.runcard b{display:block;font-size:14px}
.pill{display:inline-block;font-size:11.5px;font-weight:700;padding:1px 8px;border-radius:999px;margin:2px 4px 0 0;border:1px solid var(--line)}
.pill.ok{color:var(--ok);border-color:var(--ok)} .pill.bad{color:var(--bad);border-color:var(--bad)} .pill.warm{color:var(--gold);border-color:var(--gold)} .pill.cold{color:#60a5fa;border-color:#60a5fa}
.replay{display:grid;grid-template-columns:300px minmax(0,1fr);gap:16px;align-items:start}
.steps .st{display:grid;grid-template-columns:24px 150px 1fr;gap:8px;padding:8px 0;border-bottom:1px dashed var(--line);font-size:13.5px;opacity:.3;transition:opacity .3s}
.steps .st.on{opacity:1}
.kind{font-size:10.5px;text-transform:uppercase;letter-spacing:.08em;color:var(--muted)}
.bars{display:grid;grid-template-columns:110px 1fr 44px;gap:4px 8px;font-size:12.5px;align-items:center;margin:6px 0}
.bar{height:8px;border-radius:6px;background:var(--panel2);overflow:hidden}.bar i{display:block;height:100%;background:var(--teal)}
.bar i.low{background:var(--bad)} .bar i.mid{background:var(--gold)}
.draft{border:1px solid var(--line);border-radius:12px;padding:10px 12px;margin:8px 0;background:var(--panel)}
.draft.win{border-color:var(--ok)}
.tg svg{width:100%;background:var(--panel2);border-radius:12px}
.tg .t rect{fill:var(--panel);stroke:var(--teal);stroke-width:2}.tg .t.drop rect{stroke:#64748b;stroke-dasharray:4 4;opacity:.6}.tg .t.m rect{stroke:var(--violet)}
.tg text{fill:var(--ink);font-size:11px}.tg path{fill:none;stroke:var(--accent);stroke-width:2}
.cols2{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.memitem pre,.steps pre{white-space:pre-wrap;word-break:break-word}
.sd{margin-top:6px}
.memitem{border:1px solid var(--line);border-left:4px solid var(--teal);border-radius:10px;padding:10px 12px;margin:8px 0;background:var(--panel)}
table.res tr{cursor:pointer} table.res tr:hover td{background:var(--panel2)} table.res tr.on td{background:color-mix(in srgb,var(--accent) 14%,transparent)}
.ev{font-size:13px} .ev li{margin:2px 0}
.heat{border-collapse:separate;border-spacing:3px;font-size:12.5px} .heat td,.heat th{border:none;padding:0;text-align:center}
.heat th{font-size:11px;font-weight:700;color:var(--muted);text-transform:none;letter-spacing:0;max-width:96px;padding:4px;vertical-align:bottom}
.heat th.rowh{text-align:left;max-width:none;white-space:nowrap;padding-right:10px;color:var(--ink);font-size:13px}
.heat a.cell{display:block;width:72px;height:34px;line-height:34px;border-radius:8px;color:#0b1220;font-weight:800;text-decoration:none}
.heat .na{background:repeating-linear-gradient(45deg,var(--panel2),var(--panel2) 6px,var(--panel) 6px,var(--panel) 12px);color:var(--muted);font-weight:600;font-size:11px;line-height:1.2;display:flex;align-items:center;justify-content:center;width:72px;height:34px;border-radius:8px}
.pcards{display:grid;grid-template-columns:repeat(auto-fill,minmax(330px,1fr));gap:14px}
.pcard{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:14px 16px;display:flex;flex-direction:column;gap:6px}
.pcard h3 a{color:var(--ink);text-decoration:none} .pcard h3 a:hover{color:var(--accent)}
.mini{display:grid;grid-template-columns:repeat(4,1fr);gap:6px;margin-top:4px}.mini div{background:var(--panel2);border-radius:10px;padding:6px 8px;font-size:12px;color:var(--muted)}
.mini b{display:block;color:var(--ink);font-size:16px}
.pipe{width:100%;background:var(--panel);border:1px solid var(--line);border-radius:16px}
.pipe rect{fill:var(--panel2);stroke:var(--c);stroke-width:2.4}.pipe .hot rect{fill:color-mix(in srgb,var(--c) 30%,var(--panel2));stroke-width:4;filter:drop-shadow(0 0 10px var(--c))}
.pipe text{fill:var(--ink);font-weight:700;font-size:14px}.pipe .pl{fill:var(--muted);font-weight:500;font-size:12.5px}
.pipe .pe{stroke:#64748b;stroke-width:2;fill:none;color:#64748b}.pipe .pe.dash{stroke-dasharray:6 5}
#scatter{width:100%;background:var(--panel);border:1px solid var(--line);border-radius:16px}
#scatter text{fill:var(--muted);font-size:12px}#scatter .lab{fill:var(--ink);font-size:12px;font-weight:700}
#scatter circle{stroke:#0b1220;stroke-width:1.5;cursor:pointer}
@media(max-width:900px){.flowwrap,.replay,.cols2{grid-template-columns:1fr}#npanel{position:static}}
"""

PATTERN_TEMPLATE = r"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>%%TITLE%% · Kartify workflow patterns</title>
<meta name="description" content="%%TAGLINE%%">
<style>%%CSS%%</style></head><body>
<canvas data-universe="ambient" aria-hidden="true"></canvas>
%%NAV%%
<main>
<section class="hero">
<canvas data-universe="hero" data-riders="4" aria-hidden="true"></canvas>
<div class="kicker"><svg data-csig="graph" width="22" height="22"></svg>Workflow pattern · %%FAMILY%%</div>
<h1>%%NAME%%</h1>
<p class="lede">%%TAGLINE%%</p>
<div class="stat" data-stagger>
<div><b>%%S_PASS%%</b><span>passed the grader (%%S_N%% runs)</span></div><div><b>%%S_QUALITY%%</b><span>mean quality (0-1)</span></div>
<div><b>%%S_LAT%% s</b><span>median latency</span></div><div><b>%%S_CALLS%%</b><span>model calls per turn (doc: %%CALLS%%)</span></div>
<div><b>%%S_TOKENS%%</b><span>tokens per turn</span></div><div><b>%%S_COST%%</b><span>per 1,000 turns</span></div></div>
%%SPLIT%%
<p class="small muted">Measured on %%N_CASES%% golden questions with <code>%%MODEL%%</code> on %%CAPTURED%%. Same evidence pack and same grader for every pattern. Five patterns ran at the same time, so latency includes API queueing. Small samples: read them as a demo, not a benchmark.</p>
</section>

<section id="idea">
<div class="kicker"><svg data-csig="idea" width="20" height="20"></svg>The idea</div>
<h2>What it does and why</h2>
<div class="grid2"><div><p>%%IDEA%%</p><p>%%INTUITION%%</p><p class="small muted"><b>Where it comes from.</b> %%ORIGIN%%</p></div>
<div class="card"><h3>How Kartify runs it</h3><ol class="small">%%STEPS%%</ol><p class="small"><b>Best for:</b> %%BEST_FOR%% · <b>relative cost:</b> %%COST%%</p></div></div>
</section>

<section id="flow">
<div class="kicker"><svg data-csig="graph" width="20" height="20"></svg>The flow</div>
<h2>Click a node · replay a run below and watch it move</h2>
<p class="legend"><span><i class="sw" style="background:#0E7490"></i>input</span><span><i class="sw" style="background:#7C3AED"></i>LLM</span><span><i class="sw" style="background:#B4322A"></i>grader</span><span><i class="sw" style="background:#0B8A6F"></i>memory</span><span><i class="sw" style="background:#334155"></i>code</span><span><i class="sw" style="background:#16A34A"></i>output</span></p>
<div class="flowwrap"><div>%%FLOW%%</div><div class="card" id="npanel"><h3>Click a node</h3><p class="muted small">Every node is a step this pattern records in its trace. Picking a run below also shows what that node did in that run.</p></div></div>
</section>

<section id="replays">
<div class="kicker"><svg data-csig="trace" width="20" height="20"></svg>Real runs · every golden question</div>
<h2>Replays</h2>
<p class="small muted">Questions the graph answers before <code>compose</code> never reach a pattern: %%SKIPPED%%.</p>
<div class="filters">
<label>Question<select id="fCase"><option value="">all questions</option></select></label>
<label>Intent<select id="fIntent"><option value="">all intents</option></select></label>
<label>Result<select id="fRes"><option value="">pass and fail</option><option value="pass">passed</option><option value="fail">failed</option></select></label>
<label style="%%LEARN_DISPLAY%%">Memory<select id="fPass"><option value="">cold and warm</option><option value="cold">cold (empty memory)</option><option value="warm">warm (learned)</option></select></label>
<label>Search in replies<input id="fText" placeholder="e.g. refund, 29 July"></label>
<span class="small muted" id="fCount"></span></div>
<div class="replay"><div class="runlist" id="runlist"></div><div id="rdetail" class="card"><p class="muted">Pick a run.</p></div></div>
</section>

<section id="results">
<div class="kicker"><svg data-csig="chart" width="20" height="20"></svg>Results</div>
<h2>Every run (follows the filters above)</h2>
<div class="tablewrap"><table class="res"><thead><tr><th>question</th><th>intent / decision</th><th>memory</th><th>result</th><th>quality</th><th>g / p / c</th><th>seconds</th><th>calls</th><th>tokens</th><th>cost</th></tr></thead><tbody id="restable"></tbody></table></div>
</section>

<section id="memory" style="%%LEARN_DISPLAY%%">
<div class="kicker"><svg data-csig="key" width="20" height="20"></svg>What it learned</div>
<h2>The memory after both passes</h2>
<p class="small muted">Stored in the <code>pattern_memory</code> table (Admin → Workflows shows and clears it). The cold pass started from an empty memory; the warm pass used what the cold pass wrote.</p>
<div id="memlist"></div>
</section>

<section id="guide">
<div class="kicker"><svg data-csig="docs" width="20" height="20"></svg>Field guide</div>
<h2>When to use it, and what to watch</h2>
<div class="grid3" data-stagger>
<div class="card"><h3>✅ Strengths</h3><ul class="small">%%STRENGTHS%%</ul></div>
<div class="card"><h3>⚠️ Weaknesses</h3><ul class="small">%%WEAKNESSES%%</ul></div>
<div class="card"><h3>🎯 Use when</h3><ul class="small">%%USE_WHEN%%</ul><h3>🚫 Avoid when</h3><ul class="small">%%AVOID_WHEN%%</ul></div>
<div class="card"><h3>🛠️ Production tips</h3><ul class="small">%%TIPS%%</ul></div>
<div class="card"><h3>🧪 Try it yourself</h3><ul class="small">%%EXERCISES%%</ul><p class="small muted">In the app: Admin → 🧩 Workflows sets the default pattern; chats can run patterns side by side.</p></div>
<div class="card"><h3>📉 What failed in these runs</h3><ul class="small" id="failmodes"></ul></div>
</div>
</section>

<section id="settings">
<div class="kicker"><svg data-csig="gate" width="20" height="20"></svg>Settings</div>
<h2>Knobs, defaults and the Optuna search space</h2>
<div class="grid2"><div class="tablewrap"><table><thead><tr><th>setting</th><th>meaning</th></tr></thead><tbody>%%KNOBS%%</tbody></table></div>
<div><p class="small"><b>Defaults:</b> <code>%%DEFAULTS%%</code> (change them in Admin → Workflows → Pattern settings).</p>
<p class="small"><b>Optuna search space</b> (<code>kartify/optuna_lab.py</code>):</p><pre><code>%%SEARCH%%</code></pre></div></div>
</section>

<section id="evidence">
<div class="kicker"><svg data-csig="chart" width="20" height="20"></svg>Experiments</div>
<h2>What the published experiments say</h2>
<p class="small muted">From <code>experiments/published/</code> (made by <code>scripts/publish_results.sh</code>): offline comparisons (eval), A/B arms (ab), shadow runs (shadow), Optuna tuning (tune) and the LLM pairwise judge.</p>
<div class="grid2"><div id="pubroles"></div><div id="pubprefs"></div></div>
</section>

<section id="code">
<div class="kicker"><svg data-csig="server" width="20" height="20"></svg>The code</div>
<h2>The implementation (<code>kartify/patterns.py</code>)</h2>
<div class="grid2"><pre><code>%%CODE%%</code></pre><div><h3>Shared by every pattern: write · grade · revise · run</h3><pre><code>%%HELPERS%%</code></pre></div></div>
</section>

<section id="prompts">
<div class="kicker"><svg data-csig="docs" width="20" height="20"></svg>Contracts</div>
<h2>The prompts and JSON schemas it uses</h2>
<p class="small muted">From <code>kartify/prompts.py</code>; in the app they come from the MLflow Prompt Registry (alias <code>production</code>).</p>
<div class="btns" id="pbtns"></div><div class="grid2"><pre><code id="promptBox"></code></pre><pre><code id="schemaBox"></code></pre></div>
</section>
<p class="btns" style="justify-content:space-between;margin-top:24px">%%PREV%% <a href="index.html">All patterns</a> %%NEXT%%</p>
</main>
<script>%%LU_JS%%</script>
<script>
const D=%%DATA%%;
const $=s=>document.querySelector(s),$$=s=>[...document.querySelectorAll(s)];
const esc=x=>String(x??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const pct=x=>x==null?'-':Math.round(x*100)+'%', f2=x=>x==null?'-':(+x).toFixed(2);
const CASE=Object.fromEntries(D.cases.map(c=>[c.id,c]));
const runKey=r=>r.case+'|'+(r.pass||'only');
// ── node panel ─────────────────────────────────────────────────────────────
let cur=null;
function nodePanel(n){const d=D.nodes[n];if(!d)return;$$('.flow .node').forEach(g=>g.classList.toggle('sel',g.dataset.n===n));
  $$('.flow .edge').forEach(e=>e.classList.toggle('hot',e.dataset.s===n||e.dataset.d===n));
  let h=`<h3>${esc(d.label)} <span class="tag">${esc(d.kind)}</span></h3><p class="small">${esc(d.what)}</p>`;
  if(d.prompt)h+=`<p class="small"><b>Prompt:</b> <code>${esc(d.prompt)}</code> <a href="#prompts" onclick="showPrompt('${d.prompt}')">read it</a></p>`;
  if(cur){const ss=cur.steps.filter(s=>s.node===n);if(ss.length)h+=`<h3 style="margin-top:10px">In this run</h3>`+ss.map(s=>`<p class="small"><b>${esc(s.name)}</b>: ${esc(s.summary)}</p>`).join('');
    else if(n!=='evidence'&&n!=='reply'&&n!=='memory')h+=`<p class="small muted">Not used in this run.</p>`;
    if(n==='evidence')h+=evidenceHTML(CASE[cur.case]);if(n==='reply')h+=`<div class="bubble ba small">🛒 ${esc(cur.reply)}</div>`;}
  $('#npanel').innerHTML=h;}
$$('.flow .node').forEach(g=>{g.addEventListener('click',()=>nodePanel(g.dataset.n));g.addEventListener('keydown',e=>{if(e.key==='Enter')nodePanel(g.dataset.n);});});
function evidenceHTML(c){if(!c||!c.evidence)return'';const ev=c.evidence;const row=o=>Object.entries(o).filter(([k])=>k!=='id').map(([k,v])=>`${esc(k)}: ${esc(typeof v==='object'?JSON.stringify(v):v)}`).join(' · ');
  return `<details open><summary>evidence pack</summary><ul class="ev">${(ev.facts||[]).map(f=>`<li><code>${esc(f.id)}</code> ${row(f)}</li>`).join('')}</ul>
  ${ev.decision?`<p class="small"><b>Decision (policy engine):</b> <code>${esc(ev.decision.outcome||'')}</code></p><pre><code>${esc(JSON.stringify(ev.decision,null,1))}</code></pre>`:''}
  <ul class="ev">${(ev.clauses||[]).map(k=>`<li><code>${esc(k.id)}</code> ${esc(k.title||'')} ${esc((k.text||'').slice(0,220))}</li>`).join('')}</ul></details>`;}
// ── filters ────────────────────────────────────────────────────────────────
const runs=D.runs;
const caseIds=[...new Set(runs.map(r=>r.case))];
caseIds.forEach(id=>$('#fCase').insertAdjacentHTML('beforeend',`<option value="${id}">${esc(CASE[id]?.title||id)}</option>`));
[...new Set(caseIds.map(id=>CASE[id]?.intent).filter(Boolean))].forEach(i=>$('#fIntent').insertAdjacentHTML('beforeend',`<option>${esc(i)}</option>`));
function filtered(){const fc=$('#fCase').value,fi=$('#fIntent').value,fr=$('#fRes').value,fp=$('#fPass').value,ft=$('#fText').value.toLowerCase();
  return runs.filter(r=>(!fc||r.case===fc)&&(!fi||CASE[r.case]?.intent===fi)&&(!fr||(fr==='pass')===r.passed)&&(!fp||r.pass===fp)&&(!ft||(r.reply||'').toLowerCase().includes(ft)));}
function passPill(r){return r.pass&&r.pass!=='only'?`<span class="pill ${r.pass}">${r.pass}</span>`:'';}
function resPill(r){return r.error?`<span class="pill bad">error</span>`:r.passed?`<span class="pill ok">PASS</span>`:`<span class="pill bad">FAIL</span>`;}
function refresh(){const rs=filtered();$('#fCount').textContent=`${rs.length} of ${runs.length} runs`;
  $('#runlist').innerHTML=rs.map(r=>`<div class="runcard${cur===r?' on':''}" data-k="${runKey(r)}"><b>${esc(CASE[r.case]?.title||r.case)}</b>${resPill(r)}${passPill(r)}<span class="pill">q ${f2(r.quality)}</span><span class="pill">${r.latency_s.toFixed(1)} s</span><span class="pill">${r.llm_calls} calls</span></div>`).join('')||'<p class="muted">No run matches.</p>';
  $$('#runlist .runcard').forEach(el=>el.onclick=()=>pick(runs.find(r=>runKey(r)===el.dataset.k)));
  $('#restable').innerHTML=rs.map(r=>{const c=CASE[r.case]||{};return `<tr data-k="${runKey(r)}" class="${cur===r?'on':''}"><td>${esc(c.title||r.case)}</td><td class="small">${esc(c.intent)} / ${esc(c.decision)}</td><td>${passPill(r)||'-'}</td><td>${resPill(r)}</td><td>${f2(r.quality)}</td><td class="small">${f2(r.scores.groundedness)} / ${f2(r.scores.precision)} / ${f2(r.scores.completeness)}</td><td>${r.latency_s.toFixed(1)}</td><td>${r.llm_calls}</td><td>${(r.tin+r.tout).toLocaleString()}</td><td>$${(r.cost_usd*1000).toFixed(2)}/1k</td></tr>`;}).join('');
  $$('#restable tr').forEach(el=>el.onclick=()=>{pick(runs.find(r=>runKey(r)===el.dataset.k));document.getElementById('replays').scrollIntoView({behavior:'smooth'});});}
['#fCase','#fIntent','#fRes','#fPass'].forEach(s=>$(s).addEventListener('change',refresh));$('#fText').addEventListener('input',refresh);
// ── step detail renderers ──────────────────────────────────────────────────
const list=a=>(a&&a.length)?'<ul class="small">'+a.map(x=>`<li>${esc(typeof x==='object'?JSON.stringify(x):x)}</li>`).join('')+'</ul>':'<span class="muted small">-</span>';
function thoughtGraph(r){const gen=r.steps.find(s=>s.name==='generate'),sc=r.steps.find(s=>s.name==='score + merge');if(!gen||!Array.isArray(gen.detail))return'';
  const th=gen.detail,scores=Object.fromEntries(((sc&&sc.detail&&sc.detail.scores)||[]).map(s=>[s.id,s])),merges=(sc&&sc.detail&&sc.detail.merges)||[],order=(sc&&sc.detail&&sc.detail.order)||[];
  const W=Math.max(640,th.length*130),H=250;let svg=`<svg viewBox="0 0 ${W} ${H}">`;const pos={};
  th.forEach((t,i)=>{const x=20+i*((W-40)/th.length),s=scores[t.id]||{};const keep=s.keep&&s.supported;pos[t.id]=[x+55,40];
    svg+=`<g class="t${keep?'':' drop'}"><rect x="${x}" y="14" width="110" height="52" rx="10"/><text x="${x+8}" y="32">${esc(t.id)} · ${esc(t.angle).slice(0,14)}</text><text x="${x+8}" y="50">${keep?'kept':'dropped'}${s.relevance!=null?' · rel '+s.relevance:''}</text><title>${esc(t.thought)}</title></g>`;});
  merges.forEach((m,i)=>{const id='M'+(i+1),x=40+i*160;pos[id]=[x+55,130];svg+=`<g class="t m"><rect x="${x}" y="104" width="110" height="44" rx="10"/><text x="${x+8}" y="130">${id} = ${esc(m.ids.join('+'))}</text><title>${esc(m.merged)}</title></g>`;
    m.ids.forEach(j=>{if(pos[j])svg+=`<path d="M${pos[j][0]} 66 L${x+55} 104" stroke-dasharray="4 4"/>`;});});
  const xs=order.filter(i=>pos[i]);svg+=`<text x="20" y="${H-46}">order →</text>`;xs.forEach((id,i)=>{const x=80+i*((W-120)/Math.max(1,xs.length));svg+=`<g class="t"><rect x="${x}" y="${H-66}" width="64" height="30" rx="8"/><text x="${x+10}" y="${H-46}">${i+1}. ${esc(id)}</text></g>`;
    if(i)svg+=`<path d="M${x-((W-120)/Math.max(1,xs.length))+64} ${H-51} L${x} ${H-51}"/>`;});
  return `<div class="tg"><p class="small"><b>The thought graph</b> (hover a node for its text): solid = kept, dashed = dropped, violet = merged nodes; the bottom row is the order the aggregator follows.</p>${svg}</svg></div>`;}
function detailHTML(s,r){const d=s.detail;if(d==null)return'';
  if(s.name.startsWith('expert.'))return `<div class="small"><b>confidence</b> ${f2(d.confidence)} · ${esc(d.assessment)}<div class="cols2"><div><b>must include</b>${list(d.must_include)}</div><div><b>risks</b>${list(d.risks)}</div></div></div>`;
  if(s.name==='advocate'||s.name==='guardian')return `<div class="small"><b>position</b> ${esc(d.position)}<div class="cols2"><div><b>arguments</b>${list(d.arguments)}</div><div><b>concedes</b>${list(d.concessions)}</div></div></div>`;
  if(s.name==='researcher')return `<div class="small"><b>need</b> ${esc(d.customer_need)}<div class="cols2"><div><b>key points</b>${list((d.key_points||[]).map(k=>k.point+' ['+(k.evidence_ids||[]).join(',')+']'))}</div><div><b>must say</b>${list(d.must_say)}<b>avoid</b>${list(d.avoid)}</div></div></div>`;
  if(s.name==='generate'&&Array.isArray(d))return list(d.map(t=>`${t.id} (${t.angle}): ${t.thought} [${(t.evidence_ids||[]).join(',')}]`));
  if(s.name==='score + merge')return thoughtGraph(r);
  if(s.name==='recall')return list(d);
  if(s.name==='reflect')return `<div class="memitem small"><b>lesson</b> ${esc(d.lesson)}${d.trigger?`<br><b>when</b> ${esc(d.trigger)}`:''}${d.mistake?`<br><b>mistake</b> ${esc(d.mistake)}`:''}</div>`;
  if(/skill/.test(s.name))return `<div class="memitem small"><b>${esc(d.name||'')}</b><pre><code>${esc(d.template||'')}</code></pre><b>checklist</b>${list(d.checklist)}</div>`;
  if(/SOP/.test(s.name))return `<div class="memitem small"><b>${esc(d.name||'')}</b><ol>${(d.steps||[]).map(x=>`<li>${esc(x)}</li>`).join('')}</ol><b>pitfalls</b>${list(d.pitfalls)}</div>`;
  if(/^(critic|vote)#/.test(s.name))return d.issues&&d.issues.length?`<b class="small">issues</b>${list(d.issues)}`:'<span class="small muted">no issues</span>';
  if(d.angle)return `<span class="small muted">angle: ${esc(d.angle)}</span>`;
  return `<details><summary>detail</summary><pre><code>${esc(JSON.stringify(d,null,1))}</code></pre></details>`;}
function bars(sc){const b=(k,v)=>{const c=v==null?'':v<.7?'low':v<.9?'mid':'';return `<span>${k}</span><span class="bar"><i class="${c}" style="width:${(v??0)*100}%"></i></span><span>${f2(v)}</span>`;};
  return `<div class="bars">${b('groundedness',sc.groundedness)}${b('precision',sc.precision)}${b('completeness',sc.completeness)}<span>policy ok</span><span></span><span>${sc.policy_ok?'✅':'❌'}</span></div>`;}
// ── replay ─────────────────────────────────────────────────────────────────
let token=0;
function moveDot(path,ms){return new Promise(res=>{const L=path.getTotalLength(),t0=performance.now(),dot=$('.flow .dot');(function f(t){const k=Math.min(1,(t-t0)/ms),p=path.getPointAtLength(L*k);dot.setAttribute('cx',p.x);dot.setAttribute('cy',p.y);k<1?requestAnimationFrame(f):res();})(t0);});}
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
async function animate(r){const my=++token;$$('.flow .node').forEach(g=>g.classList.remove('lit','visited','sel'));$$('.flow .edge,.flow .el').forEach(e=>e.classList.remove('hot'));
  $$('.flow .node,.flow .edge,.flow .el').forEach(e=>e.classList.add('dim'));
  const pre=D.nodes.memory?['memory']:[];const path=['evidence',...pre,...r.steps.map(s=>s.node).filter(Boolean),'reply'];
  for(let k=0;k<path.length;k++){if(my!==token)return;const n=path[k],g=$(`.flow .node[data-n="${CSS.escape(n)}"]`);if(g){g.classList.remove('dim');g.classList.add('lit');}
    const si=k-1-pre.length;if(si>=0&&si<r.steps.length){const row=$('#st'+si);if(row)row.classList.add('on');}
    const nx=path[k+1];if(!nx)break;const e=$$('.flow .edge').find(e=>e.dataset.s===n&&e.dataset.d===nx);
    if(e){e.classList.remove('dim');e.classList.add('hot');await moveDot(e,520);}else await sleep(380);
    if(my!==token)return;if(g){g.classList.remove('lit');g.classList.add('visited');}}
  $$('#rdetail .st').forEach(x=>x.classList.add('on'));}
function pick(r){if(!r)return;cur=r;refresh();const c=CASE[r.case]||{};const cmp=D.compare[r.case]||{};
  history.replaceState&&history.replaceState(null,'',`#case=${r.case}${r.pass&&r.pass!=='only'?'&pass='+r.pass:''}`);
  const drafts=r.drafts.map((d,i)=>`<div class="draft${d.reply===r.reply?' win':''}"><b>draft ${i+1}</b> ${d.passed?'<span class="pill ok">PASS</span>':'<span class="pill bad">FAIL</span>'}<span class="pill">score ${f2(d.score)}</span>${d.reply===r.reply?'<span class="pill ok">chosen</span>':''}
    <p class="small">${esc(d.reply)}</p>${bars(d.scores)}${(d.issues.length||d.det_issues.length)?`<b class="small">issues</b>${list([...d.det_issues.map(x=>'code: '+x),...d.issues])}`:''}</div>`).join('');
  const calls=r.calls.map(k=>`<tr><td><code>${esc(k.node)}</code></td><td>${esc(k.purpose)}</td><td>${esc(k.schema)}</td><td>${k.secs.toFixed(1)}</td><td>${k.tin.toLocaleString()} / ${k.tout}</td><td>${k.ok?'✅':'❌'}</td></tr><tr><td colspan="6"><details><summary>prompt · response</summary><pre><code>${esc(k.prompt)}</code></pre><pre><code>${esc(k.response)}</code></pre></details></td></tr>`).join('');
  const other=Object.entries(cmp).map(([p,v])=>`<div class="draft"><b>${esc(p.replace('_',' '))}</b> ${v.passed?'<span class="pill ok">PASS</span>':'<span class="pill bad">FAIL</span>'}<span class="pill">q ${f2(v.quality)}</span><p class="small">${esc(v.reply)}</p></div>`).join('');
  $('#rdetail').innerHTML=`<h3>${esc(c.title||r.case)} ${resPill(r)}${passPill(r)}</h3>
   <p class="small muted">${esc(c.customer)} · ${esc(c.order)} · intent <code>${esc(c.intent)}</code> · decision <code>${esc(c.decision)}</code> · ${r.latency_s.toFixed(1)} s · ${r.llm_calls} model calls · ${(r.tin+r.tout).toLocaleString()} tokens · $${(r.cost_usd*1000).toFixed(2)} per 1k turns · settings <code>${esc(JSON.stringify(r.params))}</code></p>
   <div class="bubble bu">🧑 ${esc(c.question)}</div><div class="bubble ba">🛒 ${esc(r.reply||'(no reply: '+r.error+')')}</div>
   <details><summary>Before compose: the shared graph (${(c.pre||[]).length} nodes) and the evidence pack</summary>
     <div class="steps">${(c.pre||[]).map(s=>`<div class="st on"><span>${s.status==='ok'?'✅':'⚠️'}</span><b>${esc(s.label)}</b><span class="small">${esc(s.summary)}${s.calls.length?` · ${s.calls.length} model call(s)`:''}</span></div>`).join('')}</div>${evidenceHTML(c)}</details>
   <h3 style="margin-top:12px">Steps of the pattern</h3>
   <div class="steps">${r.steps.map((s,i)=>`<div class="st" id="st${i}"><span>${s.kind==='grade'?(/PASS/.test(s.summary)?'✅':'❌'):s.kind==='memory'?'🧠':s.kind==='code'?'⚙️':'🤖'}</span><b>${esc(s.name)}<br><span class="kind">${esc(s.kind)}</span></b><div class="small">${esc(s.summary)}<div class="sd">${detailHTML(s,r)}</div></div></div>`).join('')}</div>
   <h3 style="margin-top:12px">Graded drafts</h3>${drafts||'<p class="muted small">none</p>'}
   ${other?`<details><summary>Same question, other patterns (critique loop · single pass)</summary>${other}</details>`:''}
   <h3 style="margin-top:12px">Model calls (${r.calls.length})</h3><div class="tablewrap"><table><thead><tr><th>node</th><th>purpose</th><th>schema</th><th>s</th><th>tokens in / out</th><th>ok</th></tr></thead><tbody>${calls}</tbody></table></div>`;
  animate(r);const sel=$('.flow .node.sel');nodePanel(sel?sel.dataset.n:'evidence');}
// ── memory, failures, published, prompts ───────────────────────────────────
$('#memlist').innerHTML=D.memory.length?D.memory.map(m=>{const c=m.content||{};return `<div class="memitem"><b>${esc(m.id)} · ${esc(m.name)}</b> <span class="pill">${esc(m.intent)} / ${esc(m.decision)}</span><span class="pill">used ${m.uses}× · ${m.successes} passed</span>
  ${c.lesson?`<p class="small">${esc(c.lesson)}</p>`:''}${c.template?`<pre><code>${esc(c.template)}</code></pre>`:''}${c.checklist?`<b class="small">checklist</b>${list(c.checklist)}`:''}
  ${c.steps?`<ol class="small">${c.steps.map(x=>`<li>${esc(x)}</li>`).join('')}</ol>`:''}${c.pitfalls?`<b class="small">pitfalls</b>${list(c.pitfalls)}`:''}</div>`;}).join(''):'<p class="muted">Nothing stored.</p>';
const issues={};runs.forEach(r=>r.drafts.forEach(d=>[...d.det_issues.map(x=>'code: '+x),...d.issues].forEach(x=>{const k=x.slice(0,140);issues[k]=(issues[k]||0)+1;})));
$('#failmodes').innerHTML=Object.entries(issues).sort((a,b)=>b[1]-a[1]).slice(0,6).map(([k,n])=>`<li>${esc(k)} <span class="muted">×${n}</span></li>`).join('')||'<li class="muted">No grader issues in these runs.</li>';
const pub=D.published;
$('#pubroles').innerHTML=`<div class="tablewrap"><table><thead><tr><th>role</th><th>runs</th><th>pass rate</th><th>quality</th></tr></thead><tbody>${Object.entries(pub.roles).map(([k,v])=>`<tr><td>${esc(k)}</td><td>${v.n}</td><td>${pct(v.pass_rate)}</td><td>${f2(v.quality)}</td></tr>`).join('')||'<tr><td colspan=4 class="muted">no published runs</td></tr>'}</tbody></table></div>
 ${pub.experiments.map(e=>`<p class="small">🧪 <b>${esc(e.name)}</b>: ${esc(e.role)} vs <code>${esc(e.other)}</code> · ${esc(e.allocation)} · ${esc(e.status)}</p>`).join('')}`;
$('#pubprefs').innerHTML=`<p class="small"><b>Pairwise judge and votes:</b> ${pub.wins} win(s), ${pub.losses} loss(es).</p>`+pub.prefs.map(p=>`<div class="draft small"><b>${esc(p.winner)}</b> beat <b>${esc(p.loser)}</b> <span class="pill">${esc(p.judge)}</span><br>${esc(p.reason)}</div>`).join('');
function showPrompt(n){$$('#pbtns button').forEach(b=>b.classList.toggle('on',b.dataset.p===n));$('#promptBox').textContent=D.prompts[n]||'';$('#schemaBox').textContent=D.schemas[n]||'';}
Object.keys(D.prompts).forEach((n,i)=>{const b=document.createElement('button');b.textContent=n;b.dataset.p=n;b.onclick=()=>showPrompt(n);$('#pbtns').appendChild(b);if(!i)showPrompt(n);});
// ── start: deep link #case=<id>&pass=<cold|warm>, else the first run ───────
const h=new URLSearchParams(location.hash.slice(1));refresh();
pick(runs.find(r=>r.case===h.get('case')&&(!h.get('pass')||r.pass===h.get('pass')))||runs.find(r=>r.passed)||runs[0]);
</script>
<script>%%SIG_JS%%</script>
</body></html>"""

INDEX_TEMPLATE = r"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Kartify · workflow patterns, compared on every question</title>
<meta name="description" content="Ten agentic workflow patterns run on the same evidence and graded by the same critic, with real replays.">
<style>%%CSS%%</style></head><body>
<canvas data-universe="ambient" aria-hidden="true"></canvas>
%%NAV%%
<main>
<section class="hero">
<canvas data-universe="hero" data-riders="5" aria-hidden="true"></canvas>
<div class="kicker"><svg data-csig="graph" width="22" height="22"></svg>Generated from real runs · docs/build_pattern_docs.py</div>
<h1>Ten ways to write one reply: agentic workflow patterns, compared on every question</h1>
<p class="lede">Every pattern gets the same evidence pack and is graded by the same critic and code verifier, so the differences you see are the pattern's own. Open a pattern to replay its runs step by step.</p>
<div class="stat" data-stagger><div><b>%%N_PATTERNS%%</b><span>patterns</span></div><div><b>%%N_CASES%%</b><span>golden questions</span></div>
<div><b>%%N_COMPOSED%%</b><span>reach compose (the rest are refused or handed over earlier)</span></div><div><b>%%N_RUNS%%</b><span>recorded pattern runs</span></div></div>
<p class="small muted">Captured with <code>%%MODEL%%</code> on %%CAPTURED%% by <code>docs/capture_pattern_atlas.py</code>. Five patterns ran at the same time, so latency includes API queueing. Small samples: read them as a demo, not a benchmark.</p>
</section>

<section id="where">
<div class="kicker"><svg data-csig="graph" width="20" height="20"></svg>Where patterns run</div>
<h2>The pattern is one node of the graph: <code>compose</code></h2>
%%PIPELINE%%
<p class="small muted">Guards, the router, the policy engine and the actions stay in code and are shared. A pattern only changes how the reply is written from the evidence. The critique loop keeps its original nodes (responder → critique ⇄ revise); every other pattern runs inside <code>compose</code>. See the <a href="../langgraph_workflow.html">LangGraph workflow</a>.</p>
</section>

<section id="patterns">
<div class="kicker"><svg data-csig="registry" width="20" height="20"></svg>The patterns</div>
<h2>Pick one to learn it</h2>
<div class="filters"><label>Family<select id="fFam"><option value="">all families</option></select></label>
<label>Learning<select id="fLearn"><option value="">all</option><option value="1">learns from experience</option><option value="0">stateless</option></select></label>
<label>Sort by<select id="fSort"><option value="">taxonomy order</option><option value="quality">quality</option><option value="pass_rate">pass rate</option><option value="latency_p50">speed</option><option value="cost_1k">cost</option></select></label>
<label>Learning patterns use<select id="fMode"><option value="warm">warm memory</option><option value="cold">cold memory</option></select></label></div>
<div class="pcards" id="pcards" data-stagger></div>
</section>

<section id="heatmap">
<div class="kicker"><svg data-csig="chart" width="20" height="20"></svg>Every pattern × every question</div>
<h2>Quality per question (click a cell to replay it)</h2>
<p class="small muted">Colour = quality (0-1); ✓ passed the grader, ✗ failed. Hatched columns are questions the graph answers before compose (no pattern runs); the label is what the graph did. The capture called the model directly, not through the AI Gateway, so the injection was refused by the router (out_of_scope) rather than by a gateway guardrail.</p>
<div class="tablewrap" style="padding:10px"><table class="heat" id="heat"></table></div>
</section>

<section id="tradeoff">
<div class="kicker"><svg data-csig="chart" width="20" height="20"></svg>The trade-off</div>
<h2>Quality against cost and speed</h2>
<div class="filters"><label>x axis<select id="fX"><option value="cost_1k">cost per 1,000 turns ($)</option><option value="latency_p50">median latency (s)</option><option value="calls">model calls per turn</option></select></label></div>
<svg id="scatter" viewBox="0 0 900 420"></svg>
</section>

<section id="choose">
<div class="kicker"><svg data-csig="idea" width="20" height="20"></svg>Choosing</div>
<h2>Which pattern when?</h2>
<div class="tablewrap"><table id="choosetable"><thead><tr><th>pattern</th><th>family</th><th>best for</th><th>calls</th><th>relative cost</th><th>measured</th></tr></thead><tbody></tbody></table></div>
<p class="small muted">Start with single pass as the control and the critique loop as the default; move a question type to a heavier pattern only when an A/B test (Admin → 🧪 A/B testing) shows it pays for itself.</p>
</section>
</main>
<script>%%LU_JS%%</script>
<script>
const D=%%DATA%%;
const $=s=>document.querySelector(s),$$=s=>[...document.querySelectorAll(s)];
const esc=x=>String(x??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const pct=x=>x==null?'-':Math.round(x*100)+'%', f2=x=>x==null?'-':(+x).toFixed(2);
const COL=['#f97316','#8b5cf6','#14b8a6','#3b82f6','#ec4899','#eab308','#22c55e','#ef4444','#06b6d4','#a855f7'];
[...new Set(D.patterns.map(p=>p.family))].forEach(f=>$('#fFam').insertAdjacentHTML('beforeend',`<option>${esc(f)}</option>`));
const st=p=>p.learns?p[$('#fMode').value]:p.all;
function qcol(q){if(q==null)return'#475569';const t=Math.max(0,Math.min(1,(q-.5)/.5));return `hsl(${Math.round(t*130)},70%,${55-t*8}%)`;}
function cards(){let ps=D.patterns.filter(p=>(!$('#fFam').value||p.family===$('#fFam').value)&&(!$('#fLearn').value||String(+p.learns)===$('#fLearn').value));
  const k=$('#fSort').value;if(k)ps=[...ps].sort((a,b)=>k==='latency_p50'||k==='cost_1k'?(st(a)[k]??1e9)-(st(b)[k]??1e9):(st(b)[k]??-1)-(st(a)[k]??-1));
  $('#pcards').innerHTML=ps.map(p=>{const s=st(p);return `<div class="pcard"><div class="kicker">${esc(p.family_full)}</div><h3><a href="${p.pid}.html">${esc(p.name)}</a>${p.learns?' <span class="pill warm">learns</span>':''}</h3><p class="small">${esc(p.idea)}</p>
   <div class="mini"><div><b>${pct(s.pass_rate)}</b>passed</div><div><b>${f2(s.quality)}</b>quality</div><div><b>${s.latency_p50??'-'} s</b>p50</div><div><b>$${(s.cost_1k||0).toFixed(2)}</b>/1k turns</div></div>
   <p class="small muted">${p.pub.wins} judge win(s) · ${p.pub.losses} loss(es) in the published experiments</p><a href="${p.pid}.html" class="small">Replays, flow, code, prompts →</a></div>`;}).join('');}
function heat(){const mode=$('#fMode').value;let h='<tr><th></th>'+D.cases.map(c=>`<th title="${esc(c.question)}">${esc(c.title)}</th>`).join('')+'</tr>';
  D.patterns.forEach(p=>{h+=`<tr><th class="rowh"><a href="${p.pid}.html" style="color:inherit">${esc(p.name)}</a></th>`+D.cases.map(c=>{
    if(!c.composed)return `<td><span class="na" title="${esc(c.outcome)}">${esc(c.outcome.replace('_',' '))}</span></td>`;
    const cell=p.cells[c.id+'|'+(p.learns?mode:'only')];if(!cell)return '<td><span class="na">-</span></td>';
    return `<td><a class="cell" href="${p.pid}.html#case=${c.id}${p.learns?'&pass='+mode:''}" style="background:${qcol(cell.q)}" title="${esc(p.name)} · ${esc(c.title)} · quality ${f2(cell.q)} · ${cell.s.toFixed(1)} s · ${cell.calls} calls${cell.err?' · '+esc(cell.err):''}">${cell.passed?'✓':'✗'} ${f2(cell.q)}</a></td>`;}).join('')+'</tr>';});
  $('#heat').innerHTML=h;}
function scatter(){const xk=$('#fX').value,W=900,H=420,L=70,B=50,T=20,R=30;const pts=D.patterns.map((p,i)=>({p,i,x:st(p)[xk],y:st(p).quality})).filter(d=>d.x!=null&&d.y!=null);
  const xmax=Math.max(...pts.map(d=>d.x))*1.15||1,ymin=Math.min(.6,...pts.map(d=>d.y)),ymax=1;const sx=x=>L+(W-L-R)*x/xmax,sy=y=>T+(H-T-B)*(1-(y-ymin)/(ymax-ymin));
  let s='';for(let k=0;k<=4;k++){const y=ymin+(ymax-ymin)*k/4,x=xmax*k/4;s+=`<line x1="${L}" x2="${W-R}" y1="${sy(y)}" y2="${sy(y)}" stroke="#24344f"/><text x="${L-8}" y="${sy(y)+4}" text-anchor="end">${y.toFixed(2)}</text><text x="${sx(x)}" y="${H-B+18}" text-anchor="middle">${x.toFixed(xk==='cost_1k'?2:1)}</text>`;}
  s+=`<text x="${(W+L)/2}" y="${H-8}" text-anchor="middle">${esc($('#fX').selectedOptions[0].text)} →</text><text x="16" y="${(H-B)/2}" transform="rotate(-90 16 ${(H-B)/2})" text-anchor="middle">mean quality ↑</text>`;
  pts.forEach(d=>{s+=`<a href="${d.p.pid}.html"><circle cx="${sx(d.x)}" cy="${sy(d.y)}" r="${8+6*(st(d.p).pass_rate||0)}" fill="${COL[d.i%COL.length]}"><title>${esc(d.p.name)}: quality ${f2(d.y)}, ${xk} ${d.x}, pass ${pct(st(d.p).pass_rate)}</title></circle><text class="lab" x="${sx(d.x)+14}" y="${sy(d.y)+4}">${esc(d.p.name.split(' (')[0])}</text></a>`;});
  $('#scatter').innerHTML=s;}
$('#choosetable tbody').innerHTML=D.patterns.map(p=>`<tr><td><a href="${p.pid}.html">${esc(p.name)}</a></td><td class="small">${esc(p.family_full)}</td><td class="small">${esc(p.best_for)}</td><td>${esc(p.calls_doc)}</td><td class="small">${esc(p.cost_doc)}</td><td class="small">${pct(p.all.pass_rate)} pass · q ${f2(p.all.quality)} · ${p.all.latency_p50} s</td></tr>`).join('');
['#fFam','#fLearn','#fSort'].forEach(s=>$(s).addEventListener('change',cards));$('#fMode').addEventListener('change',()=>{cards();heat();scatter();});$('#fX').addEventListener('change',scatter);
cards();heat();scatter();
</script>
<script>%%SIG_JS%%</script>
</body></html>"""

if __name__ == "__main__":
    build()
