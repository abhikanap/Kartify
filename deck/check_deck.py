"""Real-Chrome check of the presentation: every slide at desktop and phone width, JS errors, horizontal overflow,
broken images. Screenshots of every slide go to runs/deck/.

    .venv/bin/python deck/check_deck.py
"""
from __future__ import annotations

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
DECK = ROOT / "docs" / "Kartify_Agentic_Lifecycle_Presentation.html"
OUT = ROOT / "runs" / "deck"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    problems = []
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True, args=["--disable-gpu"])
        for label, vp in (("desktop", {"width": 1440, "height": 900}), ("phone", {"width": 390, "height": 844})):
            page = browser.new_page(viewport=vp)
            errs = []
            page.on("pageerror", lambda e: errs.append(str(e)))
            page.on("console", lambda m: errs.append(m.text) if m.type == "error" else None)
            page.goto(DECK.as_uri() + "#slide-1")
            page.wait_for_timeout(1200)
            n = page.evaluate("document.querySelectorAll('article.slide, section.slide, .slide').length")
            for i in range(1, n + 1):
                page.evaluate(f"go({i - 1})")
                page.wait_for_timeout(700)
                info = page.evaluate("""() => {
                  const all=[...document.querySelectorAll('.slide')]; const s=all[deckIndex()];
                  if(!s) return {title:'?', over:0, broken:0};
                  const over = s.scrollWidth - s.clientWidth;
                  const broken = [...s.querySelectorAll('img')].filter(i=>!i.complete||i.naturalWidth===0).length;
                  const inner = Math.max(0, ...[...s.querySelectorAll('pre,.tablewrap,table,.grid2,.grid3,.grid4,img')].filter(e=>!e.closest('.tablewrap')||e.classList.contains('tablewrap')).map(e=>e.getBoundingClientRect().right - s.getBoundingClientRect().right));
                  return {title: s.dataset.title, over: Math.max(over, inner), broken, idx: deckIndex()};
                }""")
                if label == "desktop" or i in (1, 4, 15, 25):
                    page.screenshot(path=str(OUT / f"{label}-{i:02d}.png"))
                if info["over"] > 4:
                    problems.append(f"{label} slide {i} '{info['title']}': horizontal overflow {info['over']}px")
                if info["broken"]:
                    problems.append(f"{label} slide {i} '{info['title']}': {info['broken']} broken image(s)")
            problems += [f"{label}: JS {e[:200]}" for e in errs]
            print(f"{label}: {n} slides checked")
            page.close()
        browser.close()
    for pr in problems:
        print("PROBLEM", pr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
