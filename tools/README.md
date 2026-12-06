# tools/ (vendored build helpers)

Small, dependency-free helpers the doc builders use, vendored so the repository rebuilds its docs anywhere:

| File | Used by | What it is |
| --- | --- | --- |
| `deckshell.py`, `deckshell.css`, `deckshell.js` | `deck/build_deck.py` | One-file HTML deck shell: outline, keyboard/hash navigation, light/dark, print/phone layouts, the course's line sigils |
| `living-ui.css`, `living-ui.js` | the deck and `docs/build_workflow_doc.py` | The "living UI" motion layer: animated sigils, staggered entrances, growing bars, flowing paths, star canvases (respects reduced motion) |

The architecture diagrams (`docs/architecture/`) are committed already built. Rebuilding them needs the separate
architecture-as-code engine (`build_arch.py`); point `ARCH_SKILL` at it, or skip that step, as `run_all.sh` does
automatically when it is missing.
