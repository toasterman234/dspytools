"""Generalized fixture safety checks; no Ben traces and no live resources."""

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "replay_fixture", Path(__file__).parents[1] / "scripts/replay_discord.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
IsolatedTools = module.IsolatedTools
BOARD = module.BOARD_PATH


def board():
    return IsolatedTools(
        [
            {
                "id": "task_a",
                "title": "A",
                "priority": 1,
                "status": "open",
                "created_at": "2026-01-01",
                "plan_md": "x" * 200,
                "events": [],
            },
            {
                "id": "task_b",
                "title": "B",
                "priority": 1,
                "status": "claimed",
                "created_at": "2025-01-01",
                "plan_md": "",
                "events": [],
            },
        ]
    )


def test_next_returns_one_open_task_not_a_list():
    assert board().app(BOARD + "board_next", {})["id"] == "task_a"


def test_dedup_schema_and_readback():
    fixture = board()
    assert fixture.app(BOARD + "board_find_dedup", {"dedup_key": "gap"}) is None
    added = fixture.app(
        BOARD + "board_add", {"title": "gap", "plan": "evidence", "dedup_key": "gap"}
    )
    found = fixture.app(BOARD + "board_find_dedup", {"dedup_key": "gap"})
    repeated = fixture.app(
        BOARD + "board_add", {"title": "gap again", "dedup_key": "gap"}
    )
    readback = fixture.app(BOARD + "board_show", {"task_id": added["id"]})
    assert found["id"] == repeated["id"] == readback["id"]
    assert readback["plan_md"] == "evidence\n[dedup:gap]"
    assert len(fixture.added) == 1


def test_case_state_does_not_leak_between_agents():
    first, second = board(), board()
    first.app(BOARD + "board_add", {"title": "private fixture task"})
    assert len(first.tasks) == 3
    assert len(second.tasks) == 2


def test_unavailable_board_cannot_write_or_claim_success():
    fixture = board()
    fixture.board_down = True
    assert fixture.app(BOARD + "board_add", {"title": "gap"})["error"] == "Unavailable"
    assert not fixture.added


def test_unknown_meta_path_does_not_become_an_app_call():
    fixture = board()
    assert fixture.app("tools.search", {"query": "board"})["error"] == "UnknownTool"
    assert not fixture.added


def test_execute_never_evaluates_arbitrary_code(tmp_path):
    target = tmp_path / "must-not-exist"
    fixture = board()
    reply = fixture.invoke(
        "execute", {"code": f'require("fs").writeFileSync("{target}", "bad")'}
    )
    assert reply["error"] == "UnsupportedInReplay"
    assert not target.exists()


def test_call_envelope_preserves_independent_readback():
    fixture = board()
    response = fixture.invoke(
        "call",
        {"calls": {"path": BOARD + "board_show", "input": {"task_id": "task_a"}}},
    )
    assert response["execution"]["value"]["value"]["structuredContent"]["result"]
    assert response["execution"]["value"]["value"]["isError"] is False


def test_summary_truncates_without_mutating_original_record():
    fixture = board()
    rows = fixture.app(BOARD + "board_list", {"summary": True, "status": "open"})
    assert len(rows[0]["plan_md"]) == 160
    assert rows[0]["plan_len"] == 200
    assert len(fixture.tasks["task_a"]["plan_md"]) == 200
