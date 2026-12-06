"""Build a self-contained GL-LLMOps class deck from a slides-only source file.

    python3 tools/deckshell.py Week-7/deck/week7_slides.html Week-7/Week7_Agentic_RAG_LangGraph_Interactive_Presentation.html

The source starts with a JSON header comment, then <article class="slide" data-title="..." data-section="...">
elements, then optional <style data-deck> / <script data-deck> blocks for deck-specific parts:

    <!--deck {"title": "...", "brand": "...", "meta": "...", "description": "..."}-->

The shell adds the course look (dark navy + light theme), outline sidebar with sections, keyboard/hash navigation,
fullscreen, print and phone layouts, and the living-ui layer from the interactive-web-motion skill, inlined so the deck
is one file that works offline: staggered entrances, growing bars, flowing paths, halos and star canvases. Icons are
this course's own line sigils (graph, gate, docs, gateway, trace...), whose parts wake when their card is hovered.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

KIT = Path(__file__).resolve().parent          # living-ui.css/js are vendored next to this file
HERE = Path(__file__).resolve().parent
SHELL_CSS = (HERE / "deckshell.css").read_text(encoding="utf-8")
SHELL_JS = (HERE / "deckshell.js").read_text(encoding="utf-8")

PAGE = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><meta name="description" content="{description}">
<style>
/* living-ui.css (interactive-web-motion skill), inlined */
{lu_css}
/* course deck shell (tools/deckshell.css) */
{shell_css}
/* deck-specific */
{deck_css}
</style></head><body><canvas data-universe="ambient" aria-hidden="true"></canvas><div class="app">
<header><div class="brandrow"><svg id="mark" aria-hidden="true"></svg><div><div class="brand">{brand}</div><div class="meta">{meta}</div></div></div>
<div><button onclick="document.querySelector('.side').classList.toggle('hide')">☰ Outline</button> <button onclick="document.body.classList.toggle('light')">◐ Theme</button> <button onclick="toggleFull()">⛶ Fullscreen</button></div></header>
<div class="stage"><nav class="side" aria-label="Slides"></nav><main class="workspace">
{slides}
</main></div>
<div class="footer"><button onclick="go(deckIndex()-1)">← Prev</button><div class="progress"><span id="bar"></span></div><span class="count" id="counter"></span><button onclick="go(deckIndex()+1)">Next →</button></div></div>
<script>
/* living-ui.js (interactive-web-motion skill), inlined */
{lu_js}
</script>
<script>
/* course sigils + navigation (tools/deckshell.js) */
{shell_js}
</script>
<script>
/* deck-specific */
{deck_js}
</script>
<script>DeckShell.start();</script>
</body></html>
"""


def build(src: Path, out: Path) -> None:
    text = src.read_text(encoding="utf-8")
    head = re.match(r"\s*<!--deck\s*(\{.*?\})\s*-->", text, re.S)
    if not head:
        raise SystemExit(f"{src}: missing <!--deck {{...}}--> header")
    meta = json.loads(head.group(1))
    body = text[head.end():]
    deck_css = "\n".join(re.findall(r"<style data-deck>(.*?)</style>", body, re.S))
    deck_js = "\n".join(re.findall(r"<script data-deck>(.*?)</script>", body, re.S))
    slides = re.sub(r"<style data-deck>.*?</style>|<script data-deck>.*?</script>", "", body, flags=re.S).strip()
    html = PAGE.format(title=meta["title"], description=meta.get("description", ""), brand=meta["brand"], meta=meta["meta"],
                       lu_css=(KIT / "living-ui.css").read_text(encoding="utf-8"), shell_css=SHELL_CSS, deck_css=deck_css,
                       slides=slides, lu_js=(KIT / "living-ui.js").read_text(encoding="utf-8"), shell_js=SHELL_JS,
                       deck_js=deck_js)
    out.write_text(html, encoding="utf-8")
    print(f"wrote {out} ({len(re.findall(r'<article class=.slide', slides))} slides, {len(html) // 1024} KB)")


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
