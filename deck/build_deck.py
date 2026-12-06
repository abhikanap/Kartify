"""Build the Kartify lifecycle presentation: one self-contained HTML file with the course deck shell.

    .venv/bin/python deck/build_deck.py

Reads deck/kartify_slides.template.html, fills {{SVG:<id>}} with the architecture SVGs (data URIs, so the deck works
offline as one file), {{STAGEMAPS}} with the 8 lifecycle stage maps, and {{DATA}} with the REAL numbers of this
repository's runs (scenario suites, retrieval eval, a Critique Loop example), then runs tools/deckshell.py (vendored).
"""
from __future__ import annotations

import base64
import glob
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from kartify import policy_rag  # noqa: E402

SVG = ROOT / "docs" / "architecture" / "svg"
OUT = ROOT / "docs" / "Kartify_Agentic_Lifecycle_Presentation.html"
SHELL = ROOT / "tools" / "deckshell.py"


def data_uri(path: Path) -> str:
    return "data:image/svg+xml;base64," + base64.b64encode(path.read_bytes()).decode()


def suites() -> list[dict]:
    from scenarios.results import suite_files            # local runs + scenarios/published (fresh clones)
    out = []
    for f in suite_files():
        s = json.loads(Path(f).read_text())
        if s["n"] >= 17:
            out.append(s)
    return out


def critique_example(all_suites: list[dict]) -> dict | None:
    """A real turn whose first draft failed and a later draft passed."""
    for s in reversed(all_suites):
        for r in s["rows"]:
            for t in r.get("turn_records", []):
                crits = [st for st in t["steps"] if st["kind"] == "critique" and st.get("detail")]
                if len(crits) >= 2 and not crits[0]["detail"]["passed"] and crits[-1]["detail"]["passed"]:
                    first, last = crits[0]["detail"], crits[-1]["detail"]
                    return {"scenario": r["title"], "query": t["query"], "first": first["reply"],
                            "first_scores": {k: first["crit"][k] for k in ("groundedness", "precision", "completeness", "policy_ok")},
                            "issues": (first["det_issues"] + first["crit"]["issues"])[:4], "final": last["reply"],
                            "final_scores": {k: last["crit"][k] for k in ("groundedness", "precision", "completeness", "policy_ok")},
                            "rounds": len(crits) - 1}
    return None


def main():
    all_s = suites()
    base, last = (all_s[0], all_s[-1]) if all_s else (None, None)
    ret = {v: policy_rag.evaluate(version=v) for v in ("v0", "v1", "v2")}
    data = {
        "suites": [{"id": s["suite_id"], "passed": s["passed"], "n": s["n"], "rate": round(s["pass_rate"], 3),
                    "judge": s["judge_passed"], "expect": s["expectations_passed"], "secs": s["seconds"]} for s in all_s],
        "baseline": {r["id"]: r["passed"] for r in base["rows"]} if base else {},
        "latest": {r["id"]: r["passed"] for r in last["rows"]} if last else {},
        "titles": {r["id"]: r["title"] for r in last["rows"]} if last else {},
        "calls": {r["id"]: r["llm_calls"] for r in last["rows"]} if last else {},
        "retrieval": {v: {"hit": round(r["hit_rate_at_k"], 3), "mrr": round(r["mrr"], 3)} for v, r in ret.items()},
        "critique": critique_example(all_s),
    }
    src = (ROOT / "deck" / "kartify_slides.template.html").read_text(encoding="utf-8")
    for f in SVG.glob("*.svg"):
        src = src.replace("{{SVG:" + f.stem + "}}", data_uri(f))
    stage_maps = [data_uri(SVG / f"01-kartify-system-stage-{k:02d}.svg") for k in range(8)]
    src = src.replace("{{STAGEMAPS}}", json.dumps(stage_maps))
    src = src.replace("{{DATA}}", json.dumps(data))
    if last:
        src = src.replace("{{LATEST_PASSED}}", f"{last['passed']}/{last['n']}").replace("{{BASE_PASSED}}", f"{base['passed']}/{base['n']}")
    built = ROOT / "deck" / "kartify_slides.html"
    built.write_text(src, encoding="utf-8")
    subprocess.run([sys.executable, str(SHELL), str(built), str(OUT)], check=True)
    print(f"deck: {OUT} ({OUT.stat().st_size // 1024} KB) · suites {[s['passed'] for s in all_s]}")


if __name__ == "__main__":
    main()
