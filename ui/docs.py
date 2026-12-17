"""📖 Docs: every generated document of this repository, viewable inside the app.

    LangGraph workflow   docs/langgraph_workflow.html                    (docs/build_workflow_doc.py)
    Architecture         docs/architecture/index.html + svg/*.svg         (docs/arch_specs.py + the architecture skill)
    Presentation         docs/Kartify_Agentic_Lifecycle_Presentation.html (deck/build_deck.py)
    README / policies    README.md, policies/README.md

The HTML documents are self-contained single files, embedded with components.html (an iframe with srcdoc). Inside an
iframe, links to OTHER files cannot load, so they are rewritten to point at the matching tab here, and in-page anchors
are made to scroll within the frame. Deep link: /docs?doc=workflow | architecture | deck | diagrams | readme.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from kartify import config as C
from ui.common import chip, esc, page_header, sidebar_status

DOCS_DIR = C.ROOT / "docs"
HTML_DOCS = {
    "workflow": {"title": "LangGraph workflow", "icon": "🔀", "path": DOCS_DIR / "langgraph_workflow.html", "height": 1500,
                 "desc": "Every node, edge, state key, prompt, schema and package, with real replays. Generated from the code.",
                 "build": ".venv/bin/python docs/build_workflow_doc.py"},
    "architecture": {"title": "Architecture", "icon": "🏗️", "path": DOCS_DIR / "architecture" / "index.html", "height": 1250,
                     "desc": "Four live diagrams with numbered flows; play a flow, build the system up stage by stage.",
                     "build": "python <skill>/scripts/build_arch.py docs/arch_specs.py --out docs/architecture"},
    "patterns": {"title": "Workflow patterns", "icon": "🧩", "path": DOCS_DIR / "patterns" / "index.html", "height": 1500,
                 "desc": "Ten workflow patterns compared on every golden question, with a page per pattern: flow, replays, "
                         "filters, prompts, code and experiments.",
                 "build": ".venv/bin/python docs/build_pattern_docs.py"},
    "deck": {"title": "Presentation", "icon": "🎞️", "path": DOCS_DIR / "Kartify_Agentic_Lifecycle_Presentation.html", "height": 780,
             "desc": "31 slides through the 8 lifecycle stages with the real run numbers. Click inside, then use ← → keys.",
             "build": ".venv/bin/python deck/build_deck.py"},
}
# Set by app.py (streamlit run app.py): the docs are then also real pages at /view/<file>.
DOCS_ROUTE = os.getenv("KARTIFY_DOCS_ROUTE", "")
LINK_TARGETS = {"langgraph_workflow.html": "workflow", "architecture/index.html": "architecture",
                "Kartify_Agentic_Lifecycle_Presentation.html": "deck"}

# Injected into every embedded document: in-page anchors scroll inside the frame; cross-document links show where to go.
FRAME_JS = """<script>
(function(){
  document.addEventListener('click', function(e){
    const a = e.target.closest && e.target.closest('a'); if(!a) return;
    const href = a.getAttribute('href') || '';
    if (href.startsWith('#') && href.length > 1) { const t = document.getElementById(href.slice(1));
      if (t) { e.preventDefault(); t.scrollIntoView({behavior:'smooth', block:'start'}); } return; }
    if (a.dataset.kdoc) { e.preventDefault(); toast('Open the “' + a.dataset.kdoc + '” tab of the 📖 Docs page (or Agentic lifecycle) in the app'); return; }
    // links made at runtime (heatmap cells, pattern pages): relative .html links cannot load inside this frame
    if (/^[\\w./-]+\\.html(#.*)?$/.test(href) && !/^https?:/.test(href)) { e.preventDefault();
      if (window.__KDOC_BASE) window.open(window.__KDOC_BASE + href, '_blank', 'noopener');
      else toast('Start the app with app.py to open linked pages, or pick the page in the Docs page'); }
  }, true);
  function toast(msg){ let t = document.getElementById('kd-toast'); if(!t){ t = document.createElement('div'); t.id='kd-toast';
    t.style.cssText='position:fixed;left:50%;bottom:22px;transform:translateX(-50%);background:#ea580c;color:#111;padding:10px 16px;border-radius:12px;font:600 14px system-ui;z-index:99999;box-shadow:0 8px 30px rgba(0,0,0,.35)';
    document.body.appendChild(t);} t.textContent = msg; t.style.opacity = 1; clearTimeout(t._h); t._h = setTimeout(()=>t.style.opacity=0, 3200); }
})();
</script>"""


HISTORY_SHIM = """<script>(function(){for(const m of ['replaceState','pushState']){const f=history[m].bind(history);
history[m]=function(){try{return f.apply(null,arguments);}catch(e){}};}})();</script>"""


def view_url(key: str) -> str | None:
    """URL of the document as a real page, or None when the UI was started without app.py (st.App)."""
    if not DOCS_ROUTE:
        return None
    return f"{DOCS_ROUTE}/{HTML_DOCS[key]['path'].relative_to(DOCS_DIR).as_posix()}"


@st.cache_data(show_spinner=False, max_entries=8)
def _prepared(path_str: str, mtime: float, route: str = "") -> str:
    """Read a generated HTML document and make it work inside an iframe (cached until the file changes)."""
    raw = Path(path_str).read_text(encoding="utf-8")

    def relink(m):
        href = m.group(1)
        for target, key in LINK_TARGETS.items():
            if href.endswith(target):
                if route:                                    # the real page exists: open it in a new tab
                    return f'href="{route}/{target}" target="_blank" rel="noopener"'
                return f'href="#" data-kdoc="{HTML_DOCS[key]["title"]}"'
        return m.group(0)

    raw = re.sub(r'href="((?:\.\./)?[\w/.-]+\.html)"', relink, raw)
    # srcdoc frames may not rewrite history (the deck keeps #slide-N in the URL): make those calls harmless.
    base = ""
    if route:                                                # where relative links of this document live as real pages
        rel_dir = Path(path_str).resolve().parent.relative_to(DOCS_DIR.resolve()).as_posix()
        base = f"{route}/" + ("" if rel_dir == "." else rel_dir + "/")
    raw = re.sub(r"<head>", "<head>" + HISTORY_SHIM + f"<script>window.__KDOC_BASE={json.dumps(base)};</script>", raw, count=1)
    return raw.replace("</body>", FRAME_JS + "</body>", 1) if "</body>" in raw else raw + FRAME_JS


def pattern_docs():
    """The pattern index, or one pattern's page (?p=<pattern id> deep-links to it)."""
    from kartify import patterns
    opts = ["index"] + patterns.ORDER
    want = st.query_params.get("p", "index")
    pick = st.selectbox("Page", opts, index=opts.index(want) if want in opts else 0, key="pattern-doc",
                        format_func=lambda k: "🧩 All patterns compared" if k == "index" else patterns.PATTERNS[k].name)
    if st.query_params.get("p") != pick:
        st.query_params["p"] = pick
    path = DOCS_DIR / "patterns" / f"{pick}.html"
    HTML_DOCS["_pattern"] = {**HTML_DOCS["patterns"], "path": path,
                             "title": "Workflow patterns" if pick == "index" else patterns.PATTERNS[pick].name}
    embed("_pattern")


def embed(key: str, height: int | None = None, show_meta: bool = True):
    d = HTML_DOCS[key]
    path: Path = d["path"]
    if not path.exists():
        st.warning(f"`{path.relative_to(C.ROOT)}` has not been built yet. Build it with `{d['build']}`.")
        return
    if show_meta:
        a, b, c = st.columns([4, 1.1, 1])
        a.caption(f"{d['desc']} · `{path.relative_to(C.ROOT)}` · {path.stat().st_size // 1024} KB")
        url = view_url(key)
        if url:
            b.link_button("↗ Open in new tab", url, type="primary", width="stretch",
                          help=f"The same page served by this app at {url} - full screen, shareable link.")
        else:
            b.caption("Start with `streamlit run app.py` for a new-tab link.")
        c.download_button("⬇️ Download", path.read_bytes(), file_name=path.name, mime="text/html", width="stretch",
                          key=f"dl-{key}-{height}", help="The self-contained HTML file (works offline).")
    components.html(_prepared(str(path), path.stat().st_mtime, DOCS_ROUTE), height=height or d["height"], scrolling=True)


def diagrams():
    svgs = sorted((DOCS_DIR / "architecture" / "svg").glob("*.svg"))
    if not svgs:
        st.warning("No diagrams built yet.")
        return
    main = [s for s in svgs if "-stage-" not in s.name]
    stages = [s for s in svgs if "-stage-" in s.name]
    pick = st.radio("Diagram", [s.stem for s in main], horizontal=True, label_visibility="collapsed")
    st.image(str(DOCS_DIR / "architecture" / "svg" / f"{pick}.svg"), width="stretch")
    st.caption("Live SVG: each numbered flow plays in turn. The same files are used in the README, the deck and the docs.")
    if stages:
        st.markdown("##### The system after each lifecycle stage")
        names = ["Problem framing", "See & do", "Think & act", "Evaluation", "Safety & guardrails", "Deployment", "Monitoring",
                 "Continuous improvement"]
        k = st.select_slider("Lifecycle stage", options=list(range(len(stages))),
                             format_func=lambda i: f"{i + 1} · {names[i] if i < len(names) else ''}")
        st.image(str(stages[k]), width="stretch")
        st.caption("Pink = added in this stage · solid = built earlier · faded = comes later.")


def markdown_doc(path: Path):
    text = path.read_text(encoding="utf-8")
    text = re.sub(r"^---.*?---\s*", "", text, flags=re.S)
    st.markdown(text)


TABS = [("workflow", "🔀 LangGraph workflow"), ("patterns", "🧩 Workflow patterns"), ("architecture", "🏗️ Architecture"), ("diagrams", "🖼️ Diagrams"),
        ("deck", "🎞️ Presentation"), ("readme", "📄 README"), ("policies", "📜 Policy licence")]


def page():
    page_header("Docs", "Generated from the code · workflow, architecture, diagrams, presentation · all inside the app")
    sidebar_status()
    if DOCS_ROUTE:
        st.markdown(f"Every document is also a real page of this app: [{DOCS_ROUTE}/]({DOCS_ROUTE}/) "
                    + " · ".join(f"[{d['icon']} {d['title']}]({view_url(k)})" for k, d in HTML_DOCS.items() if not k.startswith("_")))
    keys = [k for k, _ in TABS]
    wanted = st.query_params.get("doc", "workflow")
    choice = st.segmented_control("Document", keys, default=wanted if wanted in keys else "workflow",
                                  format_func=lambda k: dict(TABS)[k], label_visibility="collapsed", key="docs-choice")
    choice = choice or "workflow"
    if st.query_params.get("doc") != choice:
        st.query_params["doc"] = choice
    if choice == "patterns":
        pattern_docs()
    elif choice in HTML_DOCS:
        embed(choice)
    elif choice == "diagrams":
        diagrams()
    elif choice == "readme":
        markdown_doc(C.ROOT / "README.md")
    else:
        markdown_doc(C.POLICY_DIR / "README.md")
    with st.expander("How these documents are produced"):
        rows = "".join(f"<tr><td>{d['icon']} {esc(d['title'])}</td><td><code>{esc(d['path'].relative_to(C.ROOT))}</code></td>"
                       f"<td><code>{esc(d['build'])}</code></td></tr>" for k, d in HTML_DOCS.items() if not k.startswith("_"))
        st.markdown(f"<table><tr><th>Document</th><th>File</th><th>Rebuild</th></tr>{rows}</table>", unsafe_allow_html=True)
        st.markdown(" ".join(chip(x, "green") for x in ["graph verified against the compiled LangGraph",
                                                        "state keys verified against TurnState", "replays = real turn records",
                                                        "numbers = real scenario suites"]), unsafe_allow_html=True)
