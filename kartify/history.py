"""Chat history: every chat session and turn, kept in the operations database so earlier chats can be read again,
with the full "how this answer was made" detail, and continued if they did not end.

    chat_sessions   one row per session: who, which order, workflow pattern, A/B arm, turns, last outcome, MLflow run
    chat_turns      one row per turn: the question, the answer, and the turn's trace record and results as JSON

Written by graph.run_turn() after every chat or CLI turn. Scenario runs are not chats and are kept in their suite files.
On Render's free plan the database lives in /tmp, so history lasts until the instance restarts; point KARTIFY_OPS_DB at
a persistent disk to keep it.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone

from kartify import config as C

_LOCK = threading.Lock()
MAX_JSON = 400_000            # one turn's record, after trimming long prompts


def _db():
    C.OPS_DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(C.OPS_DB, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("""CREATE TABLE IF NOT EXISTS chat_sessions (
        session_id TEXT PRIMARY KEY, customer_id TEXT, order_id TEXT, source TEXT, started_at TEXT, updated_at TEXT,
        title TEXT, turns INTEGER, last_outcome TEXT, ended INTEGER, pattern TEXT, arm TEXT, experiment_id TEXT,
        compare TEXT, mlflow_run_id TEXT, slots TEXT, pending TEXT)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS chat_turns (
        session_id TEXT, turn_index INTEGER, created_at TEXT, query TEXT, response TEXT, outcome TEXT, pattern TEXT,
        record TEXT, result TEXT, PRIMARY KEY (session_id, turn_index))""")
    conn.execute("CREATE INDEX IF NOT EXISTS cs_customer ON chat_sessions (customer_id, updated_at)")
    return conn


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _trim(rec: dict) -> dict:
    """Keep the record small: long prompts and responses are cut, schemas dropped (the full ones are in MLflow)."""
    rec = json.loads(json.dumps(rec, default=str))
    for c in rec.get("calls", []):
        c.pop("schema", None)
        c["prompt"] = (c.get("prompt") or "")[-4000:]
        c["response_text"] = (c.get("response_text") or "")[:3000]
    return rec


def save_turn(session) -> None:
    """Upsert the session row and write its latest turn."""
    i = len(session.turns) - 1
    if i < 0:
        return
    rec, res = session.turns[i], session.results[i]
    title = session.turns[0]["query"][:80]
    rec_json = json.dumps(_trim(rec), default=str)
    res_json = json.dumps(res, default=str)
    if len(rec_json) > MAX_JSON:
        rec_json = json.dumps({**_trim(rec), "calls": []}, default=str)
    with _LOCK, _db() as conn:
        conn.execute("""INSERT INTO chat_sessions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(session_id) DO UPDATE SET updated_at=excluded.updated_at, turns=excluded.turns,
            last_outcome=excluded.last_outcome, ended=excluded.ended, mlflow_run_id=excluded.mlflow_run_id,
            compare=excluded.compare, slots=excluded.slots, pending=excluded.pending""",
                     (session.session_id, session.customer_id, session.order_id, session.source,
                      getattr(session, "started_at", rec["started_at"]), _now(), title, len(session.turns), rec["outcome"],
                      int(session.ended), session.pattern, session.arm, session.experiment_id, json.dumps(session.compare),
                      session.mlflow_run_id, json.dumps(session.slots, default=str), json.dumps(session.pending, default=str)))
        conn.execute("INSERT OR REPLACE INTO chat_turns VALUES (?,?,?,?,?,?,?,?,?)",
                     (session.session_id, i, _now(), rec["query"], rec["final_response"], rec["outcome"],
                      rec.get("pattern", session.pattern), rec_json, res_json))


def sessions(customer_id: str | None = None, limit: int = 50, query: str = "") -> list[dict]:
    q, args = "SELECT * FROM chat_sessions WHERE 1=1", []
    if customer_id:
        q += " AND customer_id=?"
        args.append(customer_id)
    if query:
        q += " AND session_id IN (SELECT session_id FROM chat_turns WHERE query LIKE ? OR response LIKE ?)"
        args += [f"%{query}%", f"%{query}%"]
    with _db() as conn:
        return [dict(r) for r in conn.execute(q + " ORDER BY updated_at DESC LIMIT ?", args + [limit])]


def load(session_id: str) -> dict | None:
    """The session row plus its turns, with the JSON decoded."""
    with _db() as conn:
        s = conn.execute("SELECT * FROM chat_sessions WHERE session_id=?", (session_id,)).fetchone()
        if not s:
            return None
        turns = [dict(r) for r in conn.execute("SELECT * FROM chat_turns WHERE session_id=? ORDER BY turn_index", (session_id,))]
    out = dict(s)
    for k in ("compare", "slots", "pending"):
        out[k] = json.loads(out[k]) if out.get(k) else None
    for t in turns:
        t["record"], t["result"] = json.loads(t["record"]), json.loads(t["result"])
    out["turn_rows"] = turns
    return out


def restore(session_id: str):
    """Rebuild a graph.Session from history, so an unfinished chat can be continued with its memory (history, slots,
    pending confirmation). The workflow pattern and A/B arm stay as they were."""
    from kartify.graph import Session
    data = load(session_id)
    if not data:
        return None
    s = Session(data["customer_id"], data["order_id"], source=data["source"] or "chat", session_id=data["session_id"],
                pattern=data["pattern"] or "critique_loop", arm=data["arm"] or "", experiment_id=data["experiment_id"] or "",
                assigned_why="restored from history", compare=data["compare"] or [])
    s.started_at = data["started_at"]
    for t in data["turn_rows"]:
        s.history.append({"user": t["query"], "assistant": t["response"]})
        s.turns.append(t["record"])
        s.results.append(t["result"])
    s.slots, s.pending, s.ended = data["slots"] or {}, data["pending"], bool(data["ended"])
    s.mlflow_run_id = None          # the old run was closed; a continued chat opens a new run with the same session_id tag
    return s


def delete(session_id: str) -> None:
    with _LOCK, _db() as conn:
        conn.execute("DELETE FROM chat_turns WHERE session_id=?", (session_id,))
        conn.execute("DELETE FROM chat_sessions WHERE session_id=?", (session_id,))


def stats() -> dict:
    with _db() as conn:
        r = conn.execute("SELECT COUNT(*) n, COALESCE(SUM(turns),0) t, COUNT(DISTINCT customer_id) c FROM chat_sessions").fetchone()
    return {"sessions": r["n"], "turns": r["t"], "customers": r["c"]}
