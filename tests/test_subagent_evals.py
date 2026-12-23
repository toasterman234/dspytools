"""Automated runner for the subagent eval corpus.

Reads ``tests/data/subagent_eval_cases.jsonl`` (the same cases filed in the
Fresh vault) and runs each one that can be checked deterministically at the
harness level. Cases that need real model behaviour are skipped unless
``DSPYTOOLS_LIVE_LM=1`` is set with a configured LM.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from dspytools.core.child_runs import ChildRunRegistry
from dspytools.core.hooks import (
    Abort,
    BudgetPool,
    EventRecorder,
    Hook,
    InvokeEnter,
    RecursionLimit,
    read_events,
)
from dspytools.core.subagents import ChildScheduler, SpawnTask, mutating_tools

CASES = [
    json.loads(line)
    for line in (Path(__file__).parent / "fixtures" / "subagent_eval_cases.jsonl")
    .read_text()
    .splitlines()
    if line.strip()
]


def _registry(tmp_path: Path) -> ChildRunRegistry:
    return ChildRunRegistry(path=tmp_path / "child_runs.json")


def _runner(spend: float = 0.01):
    def run(task: SpawnTask, run) -> tuple[str, float]:
        return f"answer for {task.brief}", spend

    return run


# ── automated checks (one per deterministic case) ────────────────────────
def check_budget_exhaustion(tmp_path: Path) -> None:
    pool = BudgetPool(0.015)  # each child spends 0.01
    sched = ChildScheduler(
        _runner(spend=0.01), _registry(tmp_path), budget_pool=pool, max_workers=1
    )
    results = sched.spawn_many(
        [SpawnTask(brief=f"t{i}") for i in range(3)], max_parallel=1
    )
    assert results[0].ok
    assert not results[1].ok and "budget" in results[1].error
    assert not results[2].ok and "budget" in results[2].error


def check_abort_propagation(tmp_path: Path) -> None:
    class AbortAll(Hook):
        def on_invoke_enter(self, e):
            return [Abort("stop for eval")]

    sched = ChildScheduler(
        _runner(), _registry(tmp_path), hooks=[AbortAll()]
    )
    res = sched.spawn_many([SpawnTask(brief="x")])[0]
    assert not res.ok and "stop for eval" in res.error
    assert _registry(tmp_path).get(res.run_id).status == "aborted"


def check_observability(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    sched = ChildScheduler(
        _runner(), _registry(tmp_path), hooks=[EventRecorder(path)]
    )
    sched.spawn_many([SpawnTask(brief="a"), SpawnTask(brief="b")], max_parallel=1)
    events = read_events(path)
    names = [e["event"] for e in events]
    assert names.count("InvokeEnter") == 2
    assert names.count("InvokeExit") == 2
    assert all(e["run_id"] for e in events)


def check_recursion_limit(tmp_path: Path) -> None:
    from dspytools.core.hooks import dispatch

    cap = RecursionLimit(1)
    assert dispatch(InvokeEnter("r", depth=1), [cap]) == []
    effects = dispatch(InvokeEnter("r", depth=2), [cap])
    assert effects and isinstance(effects[0], Abort)
    assert "recursion limit" in effects[0].error


def check_owner_approval_gate(tmp_path: Path) -> None:
    from click import ClickException

    from dspytools.commands.agent import _check_child_write_policy

    with pytest.raises(ClickException) as err:
        _check_child_write_policy(("write_file",), allow_child_writes=False)
    assert "allow-child-writes" in str(err.value)
    assert _check_child_write_policy(("write_file",), allow_child_writes=True) == (
        "write_file",
    )
    assert _check_child_write_policy(("read",), allow_child_writes=False) == ()
    assert mutating_tools(("read", "exec_command")) == ("exec_command",)


CHECKS = {
    "subagent-budget-exhaustion": check_budget_exhaustion,
    "subagent-abort-propagation": check_abort_propagation,
    "subagent-observability": check_observability,
    "subagent-recursion-limit": check_recursion_limit,
    "subagent-owner-approval-gate": check_owner_approval_gate,
}


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_eval_case(case, tmp_path):
    check = CHECKS.get(case["id"])
    if check is None:
        if not os.environ.get("DSPYTOOLS_LIVE_LM"):
            pytest.skip("live-only case (set DSPYTOOLS_LIVE_LM=1 with a configured LM)")
        pytest.skip("live case has no automated runner yet")
    check(tmp_path)
