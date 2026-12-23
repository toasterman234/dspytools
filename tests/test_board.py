import os
import sqlite3
import threading

import pytest

from dspytools.core import board
from dspytools.core.board import BoardError, owner_stop, use_actor


@pytest.fixture(autouse=True)
def _db(tmp_path, monkeypatch):
    monkeypatch.setenv("DSPYTOOLS_BOARD_DB", str(tmp_path / "board.db"))
    board.reset_connection()
    yield
    board.reset_connection()


def test_roundtrip_and_events(_db):
    t = board.add("write spec", priority=2)
    assert t["status"] == "open"
    board.claim(t["id"])
    board.note(t["id"], "step 1 done")
    board.set_status(t["id"], "done")
    events = board.show(t["id"])["events"]
    assert [e["kind"] for e in events] == ["created", "claimed", "note", "status"]
    assert board.get(t["id"])["status"] == "done"


def test_actor_attribution_and_spoofing(_db):
    t = board.add("child work")
    with use_actor("parent", "run_p", depth=0):
        board.claim(t["id"])
    with use_actor("child", "run_c", depth=1):
        with pytest.raises(BoardError):
            board.set_status(t["id"], "done", force=True)
        with pytest.raises(BoardError):
            board.note(t["id"], "child cannot touch a parent-owned task")
    ev = board.show(t["id"])["events"][-1]
    assert ev["actor"] == "parent"
    assert ev["run_id"] == "run_p"


def test_claim_race_two_connections(_db):
    t = board.add("race me")
    results = []

    def worker(name):
        conn = sqlite3.connect(os.environ["DSPYTOOLS_BOARD_DB"], timeout=5, isolation_level=None)
        try:
            conn.execute("BEGIN IMMEDIATE")
            cur = conn.execute(
                "UPDATE tasks SET status='claimed', owner_agent=? WHERE id=? AND status IN ('open','blocked')",
                (name, t["id"]),
            )
            conn.execute("COMMIT")
            results.append(cur.rowcount)
        finally:
            conn.close()

    threads = [threading.Thread(target=worker, args=(n,)) for n in ("a", "b")]
    for x in threads:
        x.start()
    for x in threads:
        x.join()
    assert sorted(results) == [0, 1]


def test_append_only_triggers(_db):
    board.add("ledger")
    conn = board._connect()
    with pytest.raises(sqlite3.DatabaseError):
        conn.execute("UPDATE task_events SET actor='x'")
    with pytest.raises(sqlite3.DatabaseError):
        conn.execute("DELETE FROM task_events")
    with pytest.raises(sqlite3.DatabaseError):
        conn.execute("DELETE FROM tasks")


def test_foreign_keys_and_parent(_db):
    t = board.add("parent")
    c = board.add("child", parent_id=t["id"])
    assert c["parent_id"] == t["id"]
    with pytest.raises(BoardError):
        board.add("orphan", parent_id="task_nope")


def test_owner_stop_refuses_without_escaping(_db):
    t = board.add("stop me")
    with owner_stop(True), use_actor("child", "run_1", depth=1):
        with pytest.raises(BoardError):
            board.claim(t["id"])
    assert board.get(t["id"])["status"] == "open"


def test_illegal_transitions(_db):
    t = board.add("matrix")
    with pytest.raises(BoardError):
        board.set_status(t["id"], "done")
    board.claim(t["id"])
    board.set_status(t["id"], "done")
    with pytest.raises(BoardError):
        board.set_status(t["id"], "open")


def test_note_append_concurrent(_db):
    t = board.add("notes")
    board.claim(t["id"])
    texts = ["n%d " % i for i in range(20)]

    def w(x):
        board.note(t["id"], x)

    threads = [threading.Thread(target=w, args=(x,)) for x in texts]
    for x in threads:
        x.start()
    for x in threads:
        x.join()
    plan = board.get(t["id"])["plan_md"]
    assert all(x.strip() in plan for x in texts)


def test_terminal_task_refuses(_db):
    t = board.add("fin")
    board.claim(t["id"])
    board.set_status(t["id"], "done")
    with pytest.raises(BoardError):
        board.note(t["id"], "too late")
    with pytest.raises(BoardError):
        board.claim(t["id"])


def test_release_and_next(_db):
    board.add("low", priority=4)
    b = board.add("high", priority=1)
    assert board.next_task()["id"] == b["id"]
    board.claim(b["id"])
    board.release(b["id"])
    assert board.get(b["id"])["status"] == "open"
