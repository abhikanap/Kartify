"""Real-Chrome check of the Streamlit app: every page loads without an exception, and one full chat turn works.

    .venv/bin/python scripts/ui_check.py http://127.0.0.1:8599 [--chat] [--out runs/ui]

Screenshots go to --out. Fails (exit 1) on any Streamlit exception block or console error.
"""
from __future__ import annotations

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

PAGES = ["chat", "simulator", "observability", "desk", "policies", "admin", "mlflow-lab", "lifecycle", "docs"]


def main(argv):
    base = argv[0] if argv else "http://127.0.0.1:8599"
    out = Path(argv[argv.index("--out") + 1]) if "--out" in argv else Path("runs/ui")
    out.mkdir(parents=True, exist_ok=True)
    problems = []
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True, args=["--disable-gpu"])
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        errors = []
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        # Streamlit's frontend probes <page>/_stcore/health and host-config on deep links, then falls back to the root.
        page.on("response", lambda r: errors.append("__ignore__") if r.status == 404 and "/_stcore/" in r.url else None)
        for name in PAGES:
            page.goto(f"{base}/" + ("" if name == "chat" else name), wait_until="networkidle", timeout=90_000)
            page.wait_for_timeout(1500)
            for _ in range(120):                     # wait until the script run finishes (status widget gone)
                if page.locator('[data-testid="stStatusWidget"]').count() == 0:
                    break
                page.wait_for_timeout(500)
            page.wait_for_timeout(1000)
            exc = page.locator('[data-testid="stException"]').all_inner_texts()
            page.screenshot(path=str(out / f"{name}.png"), full_page=True)
            print(f"{name:<14} exceptions={len(exc)} console_errors={len(errors)}")
            problems += [f"{name}: {e[:300]}" for e in exc]
            ignorable = errors.count("__ignore__")
            real = [e for e in errors if e != "__ignore__" and "favicon" not in e]
            real = real[ignorable:] if all("404" in e for e in real[:ignorable]) else real
            problems += [f"{name}: console {e[:200]}" for e in real]
            errors.clear()
        if "--chat" in argv:
            page.goto(f"{base}/", wait_until="networkidle")
            page.wait_for_timeout(2500)
            page.get_by_role("button", name="Start chat").click()
            page.wait_for_timeout(2500)
            box = page.get_by_placeholder("Ask about your order…")
            box.fill("Hi, where is my order?")
            box.press("Enter")
            page.get_by_text("How this answer was made").first.wait_for(timeout=240_000)
            page.wait_for_timeout(2000)
            page.get_by_text("How this answer was made").first.click()
            page.wait_for_timeout(1500)
            page.screenshot(path=str(out / "chat-turn.png"), full_page=True)
            exc = page.locator('[data-testid="stException"]').all_inner_texts()
            problems += [f"chat-turn: {e[:300]}" for e in exc]
            print("chat turn ok" if not exc else f"chat turn exceptions: {exc}")
        browser.close()
    for pr in problems:
        print("PROBLEM", pr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
