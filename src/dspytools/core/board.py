"""Governed SQLite task board.

Tasks are current state; task_events is the append-only ledger. Every mutation
writes both in one transaction, triggers refuse ledger rewrites, and the actor
is derived from runtime context - never from caller-supplied flags.
"""
from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import threading
import time
import uuid
from contextvars import ContextVar

from dspytools.config.settings import board_db_path

STATUSES = ("open", "claimed", "doing", "blocked", "done", "cancelled")
TERMINAL = ("done", "cancelled")
TRANSITIONS = {
    "open": ("claimed", "cancelled"),
    "claimed": ("doing", "blocked", "done", "cancelled", "open"),
    "doing": ("blocked", "done", "cancelled"),
    "blocked": ("doing", "cancelled", "done"),
    "done": (),
    "cancelled": (),
}


class BoardError(Exception):
    """Invalid board operation."""


_ACTOR = ContextVar("board_actor", default={"agent": "owner", "run_id": None, "depth": 0, "parent_id": None})
_OWNER_STOP = ContextVar("board_owner_stop", default=False)


def current_actor() -> dict:
    return dict(_ACTOR.get())


@contextlib.contextmanager
def use_actor(agent, run_id=None, depth=0, parent_id=None):
    token = _ACTOR.set({"agent": agent, "run_id": run_id, "depth": int(depth), "parent_id": parent_id})
    try:
        yield
    finally:
        _ACTOR.reset(token)


@contextlib.contextmanager
def owner_stop(value=True):
    token = _OWNER_STOP.set(bool(value))
    try:
        yield
    finally:
        _OWNER_STOP.reset(token)


_LOCK = threading.Lock()
_TX_LOCK = threading.Lock()
_CONN = None
_CONN_PID = None

_SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks (
  id TEXT PRIMARY KEY,
  title TEXT NOT NULL,
  plan_md TEXT NOT NULL DEFAULT '',
  status TEXT NOT NULL DEFAULT 'open'
    CHECK (status IN ('open','claimed','doing','blocked','done','cancelled')),
  priority INTEGER NOT NULL DEFAULT 3 CHECK (priority BETWEEN 1 AND 5),
  owner_agent TEXT,
  claimed_by_run TEXT,
  parent_id TEXT REFERENCES tasks(id),
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS task_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  task_id TEXT NOT NULL REFERENCES tasks(id),
  kind TEXT NOT NULL,
  actor TEXT NOT NULL,
  run_id TEXT,
  depth INTEGER NOT NULL DEFAULT 0,
  payload TEXT NOT NULL DEFAULT '{}',
  created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_tasks_status ON tasks(status);
CREATE INDEX IF NOT EXISTS idx_events_task ON task_events(task_id, id);
CREATE TRIGGER IF NOT EXISTS task_events_no_update BEFORE UPDATE ON task_events
  BEGIN SELECT RAISE(ABORT, 'task_events is append-only'); END;
CREATE TRIGGER IF NOT EXISTS task_events_no_delete BEFORE DELETE ON task_events
  BEGIN SELECT RAISE(ABORT, 'task_events is append-only'); END;
CREATE TRIGGER IF NOT EXISTS tasks_no_delete BEFORE DELETE ON tasks
  BEGIN SELECT RAISE(ABORT, 'tasks are never deleted'); END;
"""


def _connect() -> sqlite3.Connection:
    global _CONN, _CONN_PID
    pid = os.getpid()
    with _LOCK:
        if _CONN is not None and _CONN_PID != pid:
            _CONN = None
        if _CONN is None:
            path = board_db_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA busy_timeout=5000")
            conn.execute("PRAGMA foreign_keys=ON")
            conn.executescript(_SCHEMA)
            _CONN = conn
            _CONN_PID = pid
        return _CONN


def reset_connection():
    """Drop the singleton (tests, fork safety)."""
    global _CONN, _CONN_PID
    with _LOCK:
        if _CONN is not None:
            _CONN.close()
        _CONN = None
        _CONN_PID = None


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


@contextlib.contextmanager
def _tx(conn):
    with _TX_LOCK:
        conn.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        else:
            conn.execute("COMMIT")


def _guard():
    if _OWNER_STOP.get():
        raise BoardError("owner stop is active: board writes are refused")


def _event(conn, task_id, kind, payload=None):
    a = current_actor()
    conn.execute(
        "INSERT INTO task_events (task_id, kind, actor, run_id, depth, payload, created_at) VALUES (?,?,?,?,?,?,?)",
        (task_id, kind, a["agent"], a["run_id"], a["depth"], json.dumps(payload or {}), _now()),
    )


def _owned(task, actor, force):
    if actor["depth"] == 0:
        return
    if task.get("owner_agent") in (None, actor["agent"]):
        return
    if force:
        raise BoardError("force is owner-only (depth 0)")
    raise BoardError("task is owned by " + str(task.get("owner_agent")))


def add(title, plan="", priority=3, parent_id=None):
    title = (title or "").strip()
    if not title:
        raise BoardError("title required")
    if not 1 <= int(priority) <= 5:
        raise BoardError("priority must be 1..5")
    _guard()
    conn = _connect()
    tid = "task_" + uuid.uuid4().hex[:12]
    now = _now()
    with _tx(conn):
        if parent_id:
            if not conn.execute("SELECT 1 FROM tasks WHERE id=?", (parent_id,)).fetchone():
                raise BoardError("unknown parent " + parent_id)
        conn.execute(
            "INSERT INTO tasks (id, title, plan_md, status, priority, parent_id, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?)",
            (tid, title, plan or "", "open", int(priority), parent_id, now, now),
        )
        _event(conn, tid, "created", {"title": title})
    return get(tid)


def get(task_id):
    row = _connect().execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone()
    return dict(row) if row is not None else None


def show(task_id):
    task = get(task_id)
    if task is None:
        raise BoardError("unknown task " + task_id)
    task["events"] = [dict(r) for r in _connect().execute(
        "SELECT kind, actor, run_id, depth, payload, created_at FROM task_events WHERE task_id=? ORDER BY id", (task_id,)
    )]
    return task


def list_tasks(status=None, owner=None, stale_hours=None):
    q = "SELECT * FROM tasks WHERE 1=1"
    args = []
    if status:
        statuses = status if isinstance(status, (list, tuple)) else [s.strip() for s in str(status).split(",") if s.strip()]
        q += " AND status IN (" + ",".join("?" * len(statuses)) + ")"
        args += statuses
    if owner:
        q += " AND owner_agent=?"
        args.append(owner)
    if stale_hours:
        cutoff = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - float(stale_hours) * 3600))
        q += " AND updated_at < ?"
        args.append(cutoff)
    q += " ORDER BY priority, created_at"
    return [dict(r) for r in _connect().execute(q, args)]


def claim(task_id):
    _guard()
    a = current_actor()
    conn = _connect()
    with _tx(conn):
        task = conn.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone()
        if task is None:
            raise BoardError("unknown task " + task_id)
        task = dict(task)
        if task["status"] in TERMINAL:
            raise BoardError("task is " + task["status"])
        cur = conn.execute(
            "UPDATE tasks SET status='claimed', owner_agent=?, claimed_by_run=?, updated_at=? WHERE id=? AND status IN ('open','blocked')",
            (a["agent"], a["run_id"], _now(), task_id),
        )
        if cur.rowcount != 1:
            raise BoardError("already claimed by " + str(task["owner_agent"]))
        _event(conn, task_id, "claimed", {"agent": a["agent"], "depth": a["depth"]})
    return get(task_id)


def release(task_id):
    _guard()
    a = current_actor()
    conn = _connect()
    with _tx(conn):
        task = conn.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone()
        if task is None:
            raise BoardError("unknown task " + task_id)
        task = dict(task)
        if task["status"] != "claimed":
            raise BoardError("only claimed tasks can be released (is " + task["status"] + ")")
        _owned(task, a, False)
        conn.execute("UPDATE tasks SET status='open', owner_agent=NULL, claimed_by_run=NULL, updated_at=? WHERE id=?", (_now(), task_id))
        _event(conn, task_id, "released", {})
    return get(task_id)


def note(task_id, text):
    if not (text or "").strip():
        raise BoardError("note text required")
    _guard()
    a = current_actor()
    conn = _connect()
    with _tx(conn):
        task = conn.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone()
        if task is None:
            raise BoardError("unknown task " + task_id)
        task = dict(task)
        if task["status"] in TERMINAL:
            raise BoardError("cannot note a " + task["status"] + " task")
        _owned(task, a, False)
        conn.execute("UPDATE tasks SET plan_md = plan_md || ?, updated_at=? WHERE id=?", (text.strip() + chr(10), _now(), task_id))
        _event(conn, task_id, "note", {"text": text[:200]})
    return get(task_id)


def set_status(task_id, status, force=False):
    status = (status or "").strip()
    if status not in STATUSES:
        raise BoardError("unknown status " + status)
    _guard()
    a = current_actor()
    conn = _connect()
    with _tx(conn):
        task = conn.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone()
        if task is None:
            raise BoardError("unknown task " + task_id)
        task = dict(task)
        _owned(task, a, force)
        if status not in TRANSITIONS.get(task["status"], ()):
            raise BoardError("illegal transition " + task["status"] + " -> " + status)
        if status in TERMINAL:
            conn.execute("UPDATE tasks SET status=?, owner_agent=NULL, claimed_by_run=NULL, updated_at=? WHERE id=?", (status, _now(), task_id))
        else:
            conn.execute("UPDATE tasks SET status=?, updated_at=? WHERE id=?", (status, _now(), task_id))
        _event(conn, task_id, "status", {"from": task["status"], "to": status})
    return get(task_id)


def next_task():
    row = _connect().execute("SELECT * FROM tasks WHERE status IN ('open','claimed') ORDER BY priority, created_at LIMIT 1").fetchone()
    return dict(row) if row is not None else None


def stats():
    conn = _connect()
    out = {}
    for r in conn.execute("SELECT status, count(*) AS n FROM tasks GROUP BY status"):
        out[r["status"]] = r["n"]
    out["events"] = conn.execute("SELECT count(*) FROM task_events").fetchone()[0]
    return out