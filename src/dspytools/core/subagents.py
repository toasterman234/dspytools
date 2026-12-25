"""Bounded parallel child-agent execution (M1).

Pure orchestration: the child execution itself is a ``runner`` callable
supplied by the caller (``commands/agent.py`` builds a read-only ReAct
runner). This module owns the scheduler contract - bounded fan-out, child
records, status transitions, cost logging - and nothing about LLMs, so it
is fully testable without dspy.

The runner signature is::

    runner(task: SpawnTask, run: ChildRun) -> str | tuple[str, float]

returning either the child answer or ``(answer, spent_usd)``. Exceptions are
recorded on the child record and returned as failed results; they never kill
the fan-out.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from dspytools.core.child_runs import ChildRun, ChildRunRegistry
from dspytools.core.hooks import (
    Abort,
    Blackboard,
    BudgetExceededError,
    BudgetPool,
    Hook,
    InvokeEnter,
    InvokeExit,
    dispatch,
)
from dspytools.core.logging_config import get_logger

_log = get_logger(__name__)

DEFAULT_MAX_WORKERS = 4
DEFAULT_BUDGET_USD = 0.10
_MAX_ERROR_CHARS = 500

#: Tool-name fragments that mark a tool as able to change the world. A child
#: may only load one of these when the owner explicitly allows child writes.
MUTATING_TOOL_HINTS = (
    "write",
    "edit",
    "delete",
    "remove",
    "exec",
    "shell",
    "bash",
    "run",
    "create",
    "update",
    "patch",
    "deploy",
    "send",
    "post",
    "put",
    "push",
    "upload",
    "install",
)


def mutating_tools(names: Sequence[str]) -> tuple[str, ...]:
    """Return the tool names that look able to mutate state (by name hint)."""
    return tuple(
        n
        for n in names
        if any(hint in n.lower() for hint in MUTATING_TOOL_HINTS)
    )


def split_child_tools(
    names: Sequence[str], meta_names: Sequence[str]
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Split child tool names into gateway meta-tools and scoped Executor paths.

    Meta-tools (``search``, ``describe``, ``call``, ``execute`` ...) are
    matched by name; anything else is treated as an exact Executor tool path
    the child is allowed to call through the scoped ``call`` wrapper.
    """
    meta_set = set(meta_names)
    metas = tuple(n for n in names if n in meta_set)
    paths = tuple(n for n in names if n not in meta_set)
    return metas, paths


def ensure_scoped_path(path: str, allowed: Sequence[str]) -> None:
    """Raise PermissionError when a child tries a path outside its scope."""
    if path not in allowed:
        raise PermissionError(
            f"tool path not allowed for this child: {path}; "
            f"allowed: {sorted(allowed)}"
        )


def make_scoped_call(original: Callable[..., Any], allowed: Sequence[str]) -> Callable[..., Any]:
    """Wrap the gateway ``call`` tool so only ``allowed`` paths can be reached.

    The gateway call tool takes one ``calls`` object: ``{"path": ..., "input": ...}``.
    """

    def call(calls: dict[str, Any]) -> Any:
        """Call one of the Executor tools this child is allowed to use."""
        path = (calls or {}).get("path", "")
        ensure_scoped_path(path, allowed)
        return original(calls=calls)

    return call


@dataclass(frozen=True)
class SpawnTask:
    """One unit of delegated work."""

    brief: str
    role: str = "scout"
    tools: tuple[str, ...] = ()
    budget_usd: float | None = None
    max_iters: int = 8


@dataclass(frozen=True)
class SpawnResult:
    """Outcome of one spawned child (always returned, success or not)."""

    task_index: int
    run_id: str | None
    ok: bool
    result: str | None = None
    error: str | None = None
    spent_usd: float = 0.0
    duration_s: float = 0.0


#: runner(task, run) -> str | tuple[str, float]
Runner = Callable[[SpawnTask, ChildRun], Any]
#: observer(child, result) - called once per child in its terminal state.
ChildObserver = Callable[[ChildRun, "SpawnResult"], None]


class _AbortedError(RuntimeError):
    """Internal: a hook aborted the child."""


class ChildScheduler:
    """Runs SpawnTasks on a bounded thread pool and records every child."""

    def __init__(
        self,
        runner: Runner,
        registry: ChildRunRegistry | None = None,
        *,
        max_workers: int = DEFAULT_MAX_WORKERS,
        default_budget_usd: float = DEFAULT_BUDGET_USD,
        hooks: Sequence[Hook] = (),
        budget_pool: BudgetPool | None = None,
        on_child_finished: ChildObserver | None = None,
    ):
        self._runner = runner
        self._registry = registry or ChildRunRegistry()
        self._max_workers = max(1, max_workers)
        self._default_budget_usd = default_budget_usd
        self._hooks = tuple(hooks)
        self._budget = budget_pool
        self._on_child_finished = on_child_finished
        self._board = Blackboard()
        self._budget_stop = threading.Event()

    # ── internal ──────────────────────────────────────────────────────────
    def _finished(self, result: SpawnResult) -> SpawnResult:
        """Notify the optional observer; telemetry never kills the fan-out."""
        if self._on_child_finished is None or result.run_id is None:
            return result
        try:
            child = self._registry.get(result.run_id)
            self._on_child_finished(child, result)
        except Exception as err:  # noqa: BLE001 - observer is best-effort
            _log.warning(
                "child_finished_observer_failed",
                run_id=result.run_id,
                error=f"{type(err).__name__}: {err}"[:300],
            )
        return result

    def _run_one(self, index: int, task: SpawnTask, run: ChildRun) -> SpawnResult:
        started = time.time()
        if self._budget_stop.is_set():
            self._registry.update(run.id, status="aborted", error="budget exhausted")
            return self._finished(
                SpawnResult(
                    task_index=index,
                    run_id=run.id,
                    ok=False,
                    error="budget exhausted",
                )
            )
        self._registry.update(run.id, status="running")
        try:
            for eff in dispatch(
                InvokeEnter(
                    run.id,
                    run.parent_id,
                    run.depth,
                    data={"role": run.role, "brief": run.brief[:200]},
                ),
                self._hooks,
                self._board,
            ):
                if isinstance(eff, Abort):
                    raise _AbortedError(eff.error)
            raw = self._runner(task, run)
            if isinstance(raw, tuple):
                answer, spent = raw[0], float(raw[1] or 0.0)
            else:
                answer, spent = raw, 0.0
            if self._budget is not None:
                self._budget.spend(spent)
            dispatch(
                InvokeExit(run.id, run.parent_id, run.depth), self._hooks, self._board
            )
            self._registry.update(
                run.id,
                status="completed",
                result=str(answer)[:2000],
                spent_usd=spent,
            )
            outcome = SpawnResult(
                task_index=index,
                run_id=run.id,
                ok=True,
                result=str(answer),
                spent_usd=spent,
                duration_s=time.time() - started,
            )
        except _AbortedError as err:
            self._registry.update(run.id, status="aborted", error=str(err))
            outcome = SpawnResult(
                task_index=index,
                run_id=run.id,
                ok=False,
                error=str(err),
                duration_s=time.time() - started,
            )
        except BudgetExceededError as err:
            self._budget_stop.set()
            self._registry.update(run.id, status="failed", error=str(err))
            outcome = SpawnResult(
                task_index=index,
                run_id=run.id,
                ok=False,
                error=str(err),
                duration_s=time.time() - started,
            )
        except Exception as err:  # noqa: BLE001 - one child must not kill the fan-out
            error = f"{type(err).__name__}: {err}"[:_MAX_ERROR_CHARS]
            self._registry.update(run.id, status="failed", error=error)
            _log.warning("child_run_failed", run_id=run.id, error=error)
            outcome = SpawnResult(
                task_index=index,
                run_id=run.id,
                ok=False,
                error=error,
                duration_s=time.time() - started,
            )
        return self._finished(outcome)

    # ── public ───────────────────────────────────────────────────────────
    def spawn_many(
        self,
        tasks: Sequence[SpawnTask],
        *,
        parent_id: str | None = None,
        max_parallel: int | None = None,
        depth: int = 0,
        allow_writes: bool = False,
    ) -> list[SpawnResult]:
        """Run tasks with bounded concurrency; results are in task order."""
        if not tasks:
            return []
        workers = max(1, min(max_parallel or self._max_workers, len(tasks)))
        runs = [
            self._registry.create(
                parent_id=parent_id,
                role=task.role,
                brief=task.brief,
                tools=task.tools,
                budget_usd=(
                    task.budget_usd
                    if task.budget_usd is not None
                    else self._default_budget_usd
                ),
                depth=depth,
                allow_writes=allow_writes,
            )
            for task in tasks
        ]
        results: list[SpawnResult | None] = [None] * len(tasks)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(self._run_one, i, task, runs[i]): i
                for i, task in enumerate(tasks)
            }
            for future, i in futures.items():
                results[i] = future.result()
        done = [r for r in results if r is not None]
        _log.info(
            "spawn_many_done",
            tasks=len(tasks),
            workers=workers,
            ok=sum(1 for r in done if r.ok),
            failed=sum(1 for r in done if not r.ok),
            spent_usd=round(sum(r.spent_usd for r in done), 6),
        )
        return done
