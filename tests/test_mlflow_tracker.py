"""MLflow child-run logging contracts: subagent records become MLflow runs."""

from __future__ import annotations

import unittest

from dspytools.core.child_runs import ChildRun
from dspytools.core.mlflow_tracker import MLflowAsyncTracker, MLflowTracker
from dspytools.core.subagents import SpawnResult


class _RunInfo:
    run_id = "mlflow-run-1"


class _Run:
    info = _RunInfo()


class _RunContext:
    def __init__(self, mlflow, run_name, nested):
        self.mlflow = mlflow
        self.run_name = run_name
        self.nested = nested

    def __enter__(self):
        self.mlflow.started.append((self.run_name, self.nested))
        return _Run()

    def __exit__(self, *exc):
        return False


class FakeMlflow:
    """Records the calls MLflowTracker makes; no server, no threads."""

    def __init__(self, active=None):
        self.active = active
        self.started: list[tuple[str, bool]] = []
        self.tags: dict = {}
        self.params: dict = {}
        self.metrics: dict = {}
        self.experiment: str | None = None

    def active_run(self):
        return self.active

    def set_experiment(self, name):
        self.experiment = name

    def start_run(self, run_name=None, nested=False):
        return _RunContext(self, run_name, nested)

    def set_tag(self, key, value):
        self.tags[key] = value

    def log_param(self, key, value):
        self.params[key] = value

    def log_metric(self, key, value):
        self.metrics[key] = value


def _tracker(fake: FakeMlflow) -> MLflowTracker:
    tracker = MLflowTracker()
    tracker._mlflow = fake
    tracker._initialized = True
    tracker._disabled = False
    return tracker


def _child(**overrides) -> ChildRun:
    data = {
        "id": "run_abc123",
        "parent_id": "run_root",
        "role": "scout",
        "brief": "map the repo",
        "tools": ("read",),
        "status": "completed",
        "budget_usd": 0.10,
        "spent_usd": 0.02,
        "depth": 1,
        "allow_writes": False,
    }
    data.update(overrides)
    return ChildRun(**data)


class TestLogChildRun(unittest.TestCase):
    def test_child_run_becomes_an_mlflow_run(self):
        fake = FakeMlflow()
        result = SpawnResult(
            task_index=0,
            run_id="run_abc123",
            ok=True,
            result="done",
            spent_usd=0.02,
            duration_s=1.5,
        )
        run_id = _tracker(fake).log_child_run(_child(), result)

        self.assertEqual(run_id, "mlflow-run-1")
        self.assertEqual(fake.experiment, "dspytools")
        self.assertEqual(fake.started, [("subagent_scout_run_abc123", False)])
        self.assertEqual(fake.tags["dspytools.child_run_id"], "run_abc123")
        self.assertEqual(fake.tags["dspytools.parent_id"], "run_root")
        self.assertEqual(fake.tags["dspytools.status"], "completed")
        self.assertEqual(fake.tags["dspytools.result"], "done")
        self.assertEqual(fake.params["role"], "scout")
        self.assertEqual(fake.params["depth"], 1)
        self.assertEqual(fake.params["tools"], "read")
        self.assertEqual(fake.metrics["spent_usd"], 0.02)
        self.assertEqual(fake.metrics["duration_s"], 1.5)
        self.assertEqual(fake.metrics["ok"], 1.0)

    def test_nested_under_active_parent_run(self):
        fake = FakeMlflow(active=object())
        _tracker(fake).log_child_run(_child())
        self.assertEqual(fake.started, [("subagent_scout_run_abc123", True)])

    def test_failed_child_records_error_and_zero_ok(self):
        fake = FakeMlflow()
        _tracker(fake).log_child_run(
            _child(status="failed", error="boom"),
            SpawnResult(task_index=0, run_id="run_abc123", ok=False, error="boom"),
        )
        self.assertEqual(fake.tags["dspytools.status"], "failed")
        self.assertEqual(fake.tags["dspytools.error"], "boom")
        self.assertEqual(fake.metrics["ok"], 0.0)

    def test_disabled_tracker_starts_no_run(self):
        fake = FakeMlflow()
        tracker = _tracker(fake)
        tracker._disabled = True
        self.assertIsNone(tracker.log_child_run(_child()))
        self.assertEqual(fake.started, [])

    def test_accepts_a_plain_dict(self):
        fake = FakeMlflow()
        run_id = _tracker(fake).log_child_run(
            {"id": "run_dict", "role": "scout", "status": "completed"}
        )
        self.assertEqual(run_id, "mlflow-run-1")
        self.assertEqual(fake.tags["dspytools.child_run_id"], "run_dict")


class TestAsyncLogChildRun(unittest.TestCase):
    def test_async_tracker_enqueues_instead_of_blocking(self):
        tracker = object.__new__(MLflowAsyncTracker)
        recorded = []
        tracker._enqueue = lambda method, *args, **kwargs: recorded.append(
            (method, args, kwargs)
        )
        child = _child()
        result = SpawnResult(task_index=0, run_id="run_abc123", ok=True)

        self.assertIsNone(tracker.log_child_run(child, result))
        self.assertEqual(len(recorded), 1)
        method, args, _kwargs = recorded[0]
        self.assertEqual(args, (child, result))
        self.assertEqual(method.__name__, "log_child_run")


if __name__ == "__main__":
    unittest.main()
