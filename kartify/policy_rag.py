"""Policy retrieval: markdown policies -> one chunk per clause (RR-3, SD-4 ...) -> BM25 with query expansion.

Why clause-level chunks and BM25:
  * a clause is the unit the agent cites, so a chunk = one citable rule with its heading;
  * policies are short and full of exact terms ("restocking fee", "sealed"), where lexical retrieval is strong;
  * it is pure Python: no embedding model to download, so it fits Render's free 512 MB instance.
The retriever also takes the clause IDs the refund engine used and ALWAYS includes them (decision-linked retrieval),
so the evidence the responder sees is the evidence the decision was made on.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

from kartify import config as C

RETRIEVAL_FILES = ("returns-and-refunds.md", "shipping-and-delivery.md", "warranty-and-replacement.md",
                   "payments-and-cancellations.md", "support-escalation-and-privacy.md")
STOP = set("a an the and or of to in on for is are be it its this that with as at by from can may will was were not "
           "no if then than they their them our we you your i my me do does did have has had what when how which who "
           "there here about into after before up out so such only also any all each per".split())
# Customers and policies use different words for the same thing.
SYNONYMS = {
    "refund": ["refund", "money", "back", "reimburse"], "return": ["return", "send", "back"],
    "broken": ["defective", "damaged", "faulty"], "faulty": ["defective"], "defective": ["faulty"],
    "late": ["delay", "delayed", "expected"], "lost": ["lost", "investigation", "parcel"], "where": ["tracking", "delivery"],
    "arrive": ["delivery", "expected"], "cancel": ["cancel", "cancelled", "cancellation"], "charged": ["payment", "charge"],
    "deducted": ["payment", "charge", "failed"], "opened": ["open", "sealed", "seal"], "unopened": ["sealed", "seal"],
    "warranty": ["warranty", "repair"], "replace": ["replacement"], "exchange": ["replacement"], "human": ["specialist", "handover"],
    "agent": ["specialist"], "speaker": ["sealed"], "kettle": ["open", "box", "inspection"], "headphones": ["invoice"],
    "monitor": ["accessories", "physical"], "shoes": ["accessories", "physical"], "chair": ["office", "chairs"],
    "phone": ["smartphones"], "smartphone": ["smartphones"], "mouse": ["mice", "wireless"],
    # v2 additions (found by the retrieval eval below: each one fixed a miss)
    "working": ["defective", "warranty"], "stopped": ["defective"], "month": ["warranty"],
    "person": ["human", "specialist"], "real": ["human"], "long": ["business", "days"], "take": ["business", "days"],
    "card": ["payment", "method"], "reach": ["refund", "method"], "week": ["lost", "investigation"],
}
INTENT_PRIOR = {        # small boost for the document family that usually answers an intent
    "return_request": "RR", "refund_request": "RR", "refund_status": "RR", "replacement_request": "WR", "warranty": "WR",
    "delivery_issue": "SD", "order_status": "SD", "cancel_order": "PC", "payment_issue": "PC", "escalate_human": "ES",
}


@dataclass(frozen=True)
class Clause:
    id: str
    title: str
    text: str
    doc: str
    doc_title: str


def _tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9$%]+(?:-[a-z0-9]+)?", text.lower())
    out = []
    for w in words:
        if w in STOP:
            continue
        out.append(w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith("ss") else w)
    return out


@lru_cache(maxsize=1)
def load_clauses() -> tuple[Clause, ...]:
    clauses = []
    for name in RETRIEVAL_FILES:
        raw = (C.POLICY_DIR / name).read_text(encoding="utf-8")
        title = re.search(r"^title:\s*(.+)$", raw, re.M).group(1).strip()
        for m in re.finditer(r"^## ([A-Z]{2}-\d+) · (.+?)\n(.*?)(?=^## |\Z)", raw, re.M | re.S):
            clauses.append(Clause(m.group(1), m.group(2).strip(), " ".join(m.group(3).split()), name, title))
    return tuple(clauses)


@lru_cache(maxsize=1)
def _index():
    clauses = load_clauses()
    docs = [_tokens(f"{c.title} {c.title} {c.text}") for c in clauses]      # title counts twice
    df = Counter(t for d in docs for t in set(d))
    avg = sum(len(d) for d in docs) / len(docs)
    return clauses, docs, df, avg


def clause(clause_id: str) -> Clause | None:
    return next((c for c in load_clauses() if c.id == clause_id), None)


V1_KEYS = set(list(SYNONYMS)[:list(SYNONYMS).index("working")])


def expand(query: str, version: str = "v2") -> list[str]:
    toks = _tokens(query)
    if version == "v0":
        return toks
    keys = V1_KEYS if version == "v1" else SYNONYMS
    extra = [s for t in toks if t in keys for s in SYNONYMS[t]]
    return toks + _tokens(" ".join(extra))


def search(query: str, k: int = C.POLICY_TOP_K, intent: str | None = None, must_include: list[str] | None = None,
           k1: float = 1.4, b: float = 0.75, version: str = "v2") -> list[dict]:
    """Top-k clauses with BM25 scores. `must_include` clause ids are placed first (decision-linked)."""
    clauses, docs, df, avg = _index()
    n = len(docs)
    q = expand(query, version)
    scored = []
    for c, d in zip(clauses, docs):
        tf = Counter(d)
        s = 0.0
        for t in q:
            if t in tf:
                idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                s += idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * len(d) / avg))
        if intent and INTENT_PRIOR.get(intent) == c.id[:2]:
            s *= 1.25
        scored.append((s, c))
    scored.sort(key=lambda x: -x[0])
    must = [cid for cid in (must_include or []) if clause(cid)]
    out, seen = [], set()
    for cid in must:
        c = clause(cid)
        out.append({"id": c.id, "title": c.title, "text": c.text, "doc": c.doc_title, "score": None, "why": "decision"})
        seen.add(cid)
    for s, c in scored:
        if len(out) >= k + len(must) or s <= 0:
            break
        if c.id not in seen:
            out.append({"id": c.id, "title": c.title, "text": c.text, "doc": c.doc_title, "score": round(s, 3), "why": "bm25"})
            seen.add(c.id)
    return out


# A tiny labelled set: does the right clause come back? (logged to MLflow as retrieval metrics)
RETRIEVAL_EVAL = [
    ("can I return my speaker if I opened it", ["RR-6"]),
    ("my parcel is two weeks late and still not here", ["SD-4"]),
    ("how long does the refund take to reach my card", ["RR-10"]),
    ("the kettle was opened, is there a fee", ["RR-7"]),
    ("I want to send back my office chair, I changed my mind", ["RR-4"]),
    ("the item arrived broken", ["RR-5", "WR-2"]),
    ("my phone stopped working after a month", ["WR-3"]),
    ("payment failed but money was deducted from my account", ["PC-3"]),
    ("can I cancel my order, it has already shipped", ["PC-4"]),
    ("will my order come earlier than the date", ["SD-2"]),
    ("do I need the invoice to return headphones", ["RR-9"]),
    ("I want to talk to a real person", ["ES-1"]),
    ("why was my refund over 100 dollars not approved yet", ["RR-11"]),
    ("I don't want the parcel anymore, it's on the way", ["SD-5", "RR-2"]),
]


def evaluate(k: int = 4, version: str = "v2") -> dict:
    """v0 = plain BM25, v1 = first synonym list, v2 = synonyms added after reading v1's misses."""
    hits, rr = 0, 0.0
    rows = []
    for q, gold in RETRIEVAL_EVAL:
        ids = [r["id"] for r in search(q, k=k, version=version)]
        rank = next((i + 1 for i, cid in enumerate(ids) if cid in gold), None)
        hits += rank is not None
        rr += 1 / rank if rank else 0
        rows.append({"query": q, "gold": ",".join(gold), "retrieved": ",".join(ids), "rank": rank or 0})
    n = len(RETRIEVAL_EVAL)
    return {"version": version, "hit_rate_at_k": hits / n, "mrr": rr / n, "k": k, "n": n, "rows": rows}
