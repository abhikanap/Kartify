"""Console + rotating-file logging, safe to call on every Streamlit rerun."""
from __future__ import annotations

import logging
import re
import sys
from logging.handlers import RotatingFileHandler

from kartify import config as C


class _RunId(logging.Filter):
    def filter(self, record):
        if not hasattr(record, "run_id"):
            record.run_id = "-"
        return True


def get_logger(name: str = "kartify") -> logging.Logger:
    root = logging.getLogger("kartify")
    if not getattr(root, "_kartify_configured", False):
        C.ensure_dirs()
        root.setLevel(C.LOG_LEVEL)
        fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)-18s [%(run_id)s] %(message)s")
        for handler in (logging.StreamHandler(sys.stderr),
                        RotatingFileHandler(C.RUNS_DIR / "logs" / "app.log", maxBytes=3_000_000, backupCount=3,
                                            encoding="utf-8")):
            handler.setFormatter(fmt)
            handler.addFilter(_RunId())
            root.addHandler(handler)
        root.propagate = False
        root._kartify_configured = True
    return logging.getLogger(name)


def preview(text, n: int = 160) -> str:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    return text if len(text) <= n else text[: n - 1] + "…"
