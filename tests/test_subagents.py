"""Bounded parallel child execution contracts (M1): fan-out, isolation, records."""

from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
from pathlib import Path

from dspytools.core.child_runs import ChildRunRegistry
from dspytools.core.hooks import (
    Abort,
    BudgetPool,
    EventRecorder,
    Hook,
)
from dspytools.core.subagents import (
    ChildScheduler,
    SpawnTask,
    ensure_scoped_path,
    make_scoped_call,
    mutating_tools,
    split_child_tools,
)


class RecordingRunner:
    def __init__(self, delay: float = 0.05, fail_on: int | None = None):
        self.delay = delay
        self.fail_on = fail_on
        self.calls: list[int] = []
        self._lock = threading.Lock()
        self.active = 0
        self.max_active = 0

    def __call__(self, task: SpawnTask, run):
        with self._lock:
            self.calls.append(id(task))
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            time.sleep(self.delay)
            if self.fail_on is not None and self.calls.index(id(task)) == self.fail_on:
                raise RuntimeError("boom")
            return f"answer for {task.brief}", 0.01
        finally:
            with self._lock:
                self.active -= 1


class TestChildScheduler(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.registry = ChildRunRegistry(path=Path(self._tmp.name) / "child_runs.json")

    def tearDown(self):
        self._tmp.cleanup()

    def test_parallel_fanout(self):
        runner = RecordingRunner(delay=0.15)
        sched = ChildScheduler(runner, self.registry, max_workers=4)
        t0 = time.time()
        results = sched.spawn_many(
            [SpawnTask(brief=f"task {i}") for i in range(3)], max_parallel=3
        )
        elapsed = time.time() - t0
        self.assertEqual(len(results), 3)
        self.assertTrue(all(r.ok for r in results))
        self.assertLess(elapsed, 0.4)  # serial would be >= 0.45

    def test_results_in_task_order(self):
        sched = ChildScheduler(RecordingRunner(delay=0.02), self.registry)
        results = sched.spawn_many([SpawnTask(brief=f"t{i}") for i in range(5)])
        self.assertEqual([r.task_index for r in results], [0, 1, 2, 3, 4])
        self.assertEqual([r.result for r in results], [f"answer for t{i}" for i in range(5)])

    def test_failure_is_isolated(self):
        sched = ChildScheduler(RecordingRunner(delay=0.01, fail_on=1), self.registry)
        results = sched.spawn_many([SpawnTask(brief=f"t{i}") for i in range(3)])
        self.assertTrue(results[0].ok)
        self.assertFalse(results[1].ok)
        self.assertIn("boom", results[1].error)
        self.assertTrue(results[2].ok)
        statuses = {r.run_id: self.registry.get(r.run_id).status for r in results}
        self.assertEqual(sorted(statuses.values()), ["completed", "completed", "failed"])

    def test_concurrency_is_bounded(self):
        runner = RecordingRunner(delay=0.05)
        sched = ChildScheduler(runner, self.registry, max_workers=4)
        sched.spawn_many([SpawnTask(brief=f"t{i}") for i in range(6)], max_parallel=2)
        self.assertLessEqual(runner.max_active, 2)

    def test_records_parent_and_budget(self):
        sched = ChildScheduler(RecordingRunner(), self.registry, default_budget_usd=0.25)
        results = sched.spawn_many(
            [SpawnTask(brief="b", role="verifier", tools=("read",))], parent_id="root-9"
        )
        run = self.registry.get(results[0].run_id)
        self.assertEqual(run.parent_id, "root-9")
        self.assertEqual(run.role, "verifier")
        self.assertEqual(run.budget_usd, 0.25)
        self.assertEqual(run.tools, ("read",))
        self.assertEqual(run.status, "completed")
        self.assertAlmostEqual(run.spent_usd, 0.01)

    def test_empty(self):
        sched = ChildScheduler(RecordingRunner(), self.registry)
        self.assertEqual(sched.spawn_many([]), [])

    def test_allow_writes_recorded(self):
        sched = ChildScheduler(RecordingRunner(), self.registry)
        approved = sched.spawn_many([SpawnTask(brief="b")], allow_writes=True)[0]
        plain = sched.spawn_many([SpawnTask(brief="b")])[0]
        self.assertTrue(self.registry.get(approved.run_id).allow_writes)
        self.assertFalse(self.registry.get(plain.run_id).allow_writes)


class TestWritePolicy(unittest.TestCase):
    def test_mutating_tools_by_hint(self):
        self.assertEqual(mutating_tools(("read", "search")), ())
        self.assertEqual(
            mutating_tools(("read", "write_file", "exec_command")),
            ("write_file", "exec_command"),
        )


class TestChildScoping(unittest.TestCase):
    def test_split_meta_and_paths(self):
        metas, paths = split_child_tools(
            (
                "search",
                "call",
                'tools["things-3-mac-mini"].things_find_tasks',
                "tools.weir.webhooks.listWebhooks",
            ),
            ("search", "describe", "call", "execute", "resume"),
        )
        self.assertEqual(metas, ("search", "call"))
        self.assertEqual(
            paths,
            (
                'tools["things-3-mac-mini"].things_find_tasks',
                "tools.weir.webhooks.listWebhooks",
            ),
        )

    def test_ensure_scoped_path(self):
        ensure_scoped_path("tools.a.b", ("tools.a.b",))
        with self.assertRaises(PermissionError):
            ensure_scoped_path("tools.a.c", ("tools.a.b",))

    def test_scoped_call_forwards_allowed_and_refuses_others(self):
        forwarded = []

        def original(calls):
            forwarded.append(calls)
            return "ok"

        scoped = make_scoped_call(original, ("tools.a.b",))
        calls = {"path": "tools.a.b", "input": {"x": 1}}
        self.assertEqual(scoped(calls), "ok")
        self.assertEqual(forwarded, [calls])
        with self.assertRaises(PermissionError):
            scoped({"path": "tools.a.c", "input": {}})
        self.assertEqual(len(forwarded), 1)


class TestSchedulerHooks(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.registry = ChildRunRegistry(path=self.tmp / "child_runs.json")

    def tearDown(self):
        self._tmp.cleanup()

    def test_invoke_events_recorded(self):
        recorder = EventRecorder(self.tmp / "events.jsonl")
        sched = ChildScheduler(RecordingRunner(delay=0.01), self.registry, hooks=[recorder])
        sched.spawn_many([SpawnTask(brief="a"), SpawnTask(brief="b")], max_parallel=1)
        lines = [
            json.loads(line)
            for line in (self.tmp / "events.jsonl").read_text().splitlines()
        ]
        names = [line["event"] for line in lines]
        self.assertEqual(names.count("InvokeEnter"), 2)
        self.assertEqual(names.count("InvokeExit"), 2)

    def test_hook_abort_marks_child_aborted(self):
        class AbortAll(Hook):
            def on_invoke_enter(self, e):
                return [Abort("no children today")]

        sched = ChildScheduler(RecordingRunner(), self.registry, hooks=[AbortAll()])
        res = sched.spawn_many([SpawnTask(brief="x")])[0]
        self.assertFalse(res.ok)
        self.assertIn("no children today", res.error)
        self.assertEqual(self.registry.get(res.run_id).status, "aborted")

    def test_budget_pool_stops_fanout(self):
        pool = BudgetPool(0.015)  # each child spends 0.01
        sched = ChildScheduler(
            RecordingRunner(delay=0.01),
            self.registry,
            budget_pool=pool,
            max_workers=1,
        )
        results = sched.spawn_many(
            [SpawnTask(brief=f"t{i}") for i in range(3)], max_parallel=1
        )
        self.assertTrue(results[0].ok)
        self.assertFalse(results[1].ok)
        self.assertIn("budget", results[1].error)
        self.assertFalse(results[2].ok)
        self.assertIn("budget", results[2].error)


class TestChildObserver(unittest.TestCase):
    """The terminal-state observer is how telemetry (MLflow) sees child runs."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.registry = ChildRunRegistry(path=Path(self._tmp.name) / "child_runs.json")

    def tearDown(self):
        self._tmp.cleanup()

    def test_observer_sees_completed_child(self):
        seen = []
        sched = ChildScheduler(
            RecordingRunner(delay=0),
            self.registry,
            on_child_finished=lambda child, res: seen.append((child, res)),
        )
        results = sched.spawn_many([SpawnTask(brief="a", role="scout")])

        self.assertEqual(len(seen), 1)
        child, res = seen[0]
        self.assertEqual(child.id, results[0].run_id)
        self.assertEqual(child.status, "completed")
        self.assertEqual(child.role, "scout")
        self.assertTrue(res.ok)
        self.assertEqual(res.spent_usd, 0.01)

    def test_observer_sees_failed_child(self):
        seen = []

        def failing(task, run):
            raise RuntimeError("child exploded")

        sched = ChildScheduler(
            failing,
            self.registry,
            on_child_finished=lambda child, res: seen.append((child, res)),
        )
        results = sched.spawn_many([SpawnTask(brief="a")])

        self.assertEqual(len(seen), 1)
        child, res = seen[0]
        self.assertEqual(child.status, "failed")
        self.assertIn("child exploded", child.error or "")
        self.assertFalse(res.ok)
        self.assertEqual(res.run_id, results[0].run_id)

    def test_observer_failure_does_not_break_fanout(self):
        def broken_observer(child, res):
            raise RuntimeError("observer down")

        sched = ChildScheduler(
            RecordingRunner(delay=0),
            self.registry,
            on_child_finished=broken_observer,
        )
        results = sched.spawn_many([SpawnTask(brief=f"t{i}") for i in range(3)])
        self.assertEqual(len(results), 3)
        self.assertTrue(all(r.ok for r in results))


if __name__ == "__main__":
    unittest.main()
