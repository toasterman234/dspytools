"""Child-run records and registry for subagent orchestration (M1).

A ChildRun is one spawned child agent run: identity, parent link, role,
tool allowlist, status, budget and spend. The registry persists all runs as
one JSON document under ``data_dir()/child_runs.json`` guarded by a process
lock, so parallel children update it safely (writes are atomic through
``core._io.write_json``).

M1 is records only: no hooks, no budget enforcement, no scheduling. The
scheduler lives in ``core/subagents.py``; the CLI surface in
``commands/agent.py`` (``agent spawn`` / ``agent tree``).
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from dspytools.config.settings import data_dir
from dspytools.core._io import try_read_json, write_json
from dspytools.core.logging_config import get_logger

_log = get_logger(__name__)

#: Terminal statuses never transition again.
TERMINAL_STATUSES = ("completed", "failed", "aborted", "cancelled")
#: Every status a ChildRun may hold.
STATUSES = ("pending", "running", *TERMINAL_STATUSES)


@dataclass
class ChildRun:
    """One child agent run (persisted)."""

    id: str
    parent_id: str | None
    role: str
    brief: str
    tools: tuple[str, ...] = ()
    status: str = "pending"
    budget_usd: float = 0.0
    spent_usd: float = 0.0
    depth: int = 0
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    result: str | None = None
    error: str | None = None
    allow_writes: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ChildRun:
        known = {f for f in cls.__dataclass_fields__}
        fields = {k: v for k, v in data.items() if k in known}
        fields["tools"] = tuple(fields.get("tools") or ())
        return cls(**fields)


class ChildRunRegistry:
    """Thread-safe JSON registry of child runs (one document, atomic writes)."""

    def __init__(self, path: Path | None = None):
        self._path = path or (data_dir() / "child_runs.json")
        self._lock = threading.Lock()

    # ── internal ──────────────────────────────────────────────────────────
    def _load(self) -> dict[str, dict[str, Any]]:
        return try_read_json(self._path, default={}) or {}

    def _save(self, runs: dict[str, dict[str, Any]]) -> None:
        write_json(self._path, runs)

    # ── public ───────────────────────────────────────────────────────────
    def create(
        self,
        *,
        parent_id: str | None,
        role: str,
        brief: str,
        tools: tuple[str, ...] | list[str] = (),
        budget_usd: float = 0.0,
        depth: int = 0,
        allow_writes: bool = False,
    ) -> ChildRun:
        """Register a new pending child run and return it."""
        run = ChildRun(
            id=f"run_{uuid.uuid4().hex[:12]}",
            parent_id=parent_id,
            role=role,
            brief=brief,
            tools=tuple(tools),
            budget_usd=budget_usd,
            depth=depth,
            allow_writes=allow_writes,
        )
        with self._lock:
            runs = self._load()
            runs[run.id] = run.to_dict()
            self._save(runs)
        _log.info("child_run_created", run_id=run.id, parent_id=parent_id, role=role)
        return run

    def update(self, run_id: str, **fields: Any) -> ChildRun:
        """Update fields of an existing run (status/spent/result/error/...)."""
        with self._lock:
            runs = self._load()
            if run_id not in runs:
                raise KeyError(f"unknown child run: {run_id}")
            data = runs[run_id]
            status = fields.get("status")
            if status is not None and status not in STATUSES:
                raise ValueError(f"invalid child status: {status}")
            if data.get("status") in TERMINAL_STATUSES and status is not None:
                raise ValueError(
                    f"child run {run_id} is terminal ({data['status']}); cannot set {status}"
                )
            data.update(fields)
            data["updated_at"] = time.time()
            runs[run_id] = data
            self._save(runs)
        return ChildRun.from_dict(data)

    def get(self, run_id: str) -> ChildRun:
        runs = self._load()
        if run_id not in runs:
            raise KeyError(f"unknown child run: {run_id}")
        return ChildRun.from_dict(runs[run_id])

    def all(self) -> list[ChildRun]:
        return [ChildRun.from_dict(d) for d in self._load().values()]

    def children_of(self, parent_id: str) -> list[ChildRun]:
        return [r for r in self.all() if r.parent_id == parent_id]

    def tree(self, root_id: str) -> list[ChildRun]:
        """Breadth-first subtree rooted at root_id (inclusive)."""
        by_parent: dict[str | None, list[ChildRun]] = {}
        for run in self.all():
            by_parent.setdefault(run.parent_id, []).append(run)
        out: list[ChildRun] = []
        queue = [root_id]
        while queue:
            current = queue.pop(0)
            for child in sorted(by_parent.get(current, []), key=lambda r: r.created_at):
                out.append(child)
                queue.append(child.id)
        return out

    def cancel(self, run_id: str) -> ChildRun:
        run = self.get(run_id)
        if run.status in TERMINAL_STATUSES:
            return run
        return self.update(run_id, status="cancelled")
