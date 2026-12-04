"""Receipts: every engine result gets an ID, stored with inputs, method and outputs
in an append-only SQLite audit log, so the agent can cite numbers traceably."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path

DB = Path(__file__).resolve().parents[1] / "data" / "audit.sqlite"


def _conn():
    DB.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DB)
    c.execute("""CREATE TABLE IF NOT EXISTS receipts (
        id TEXT PRIMARY KEY, ts REAL, tool TEXT, inputs TEXT, method TEXT, outputs TEXT)""")
    return c


def _default(o):
    try:
        import numpy as np
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:
        pass
    return str(o)


def issue(tool: str, inputs: dict, outputs: dict, method: str = "") -> str:
    payload = json.dumps({"tool": tool, "inputs": inputs, "t": time.time()}, default=_default, sort_keys=True)
    rid = "R-" + hashlib.sha1(payload.encode()).hexdigest()[:6]
    with _conn() as c:
        c.execute("INSERT OR REPLACE INTO receipts VALUES (?,?,?,?,?,?)",
                  (rid, time.time(), tool, json.dumps(inputs, default=_default),
                   method or outputs.get("method", ""), json.dumps(outputs, default=_default)[:200_000]))
    return rid


def get(rid: str) -> dict | None:
    with _conn() as c:
        r = c.execute("SELECT id, ts, tool, inputs, method, outputs FROM receipts WHERE id=?", (rid,)).fetchone()
    if not r:
        return None
    return {"id": r[0], "time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(r[1])), "tool": r[2],
            "inputs": json.loads(r[3]), "method": r[4], "outputs": json.loads(r[5])}


def recent(n=20):
    with _conn() as c:
        rows = c.execute("SELECT id, ts, tool FROM receipts ORDER BY ts DESC LIMIT ?", (n,)).fetchall()
    return [{"id": a, "time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(b)), "tool": t} for a, b, t in rows]
