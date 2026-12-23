"""Child-run registry contracts (M1): identity, persistence, tree, terminal states."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from dspytools.core.child_runs import ChildRun, ChildRunRegistry


class TestChildRunRegistry(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = Path(self._tmp.name) / "child_runs.json"
        self.reg = ChildRunRegistry(path=self.path)

    def tearDown(self):
        self._tmp.cleanup()

    def test_create_and_get_roundtrip(self):
        run = self.reg.create(
            parent_id="root-1",
            role="scout",
            brief="map the repo",
            tools=("read",),
            budget_usd=0.05,
            depth=1,
        )
        self.assertTrue(run.id.startswith("run_"))
        self.assertEqual(run.status, "pending")
        got = self.reg.get(run.id)
        self.assertIsInstance(got, ChildRun)
        self.assertEqual(got.parent_id, "root-1")
        self.assertEqual(got.tools, ("read",))
        self.assertEqual(got.budget_usd, 0.05)
        self.assertEqual(got.depth, 1)

    def test_update_and_terminal_state(self):
        run = self.reg.create(parent_id=None, role="worker", brief="b")
        self.reg.update(run.id, status="running")
        done = self.reg.update(run.id, status="completed", result="ok", spent_usd=0.02)
        self.assertEqual(done.status, "completed")
        self.assertEqual(done.result, "ok")
        with self.assertRaises(ValueError):
            self.reg.update(run.id, status="running")  # terminal -> no transition
        with self.assertRaises(ValueError):
            self.reg.update(run.id, status="bogus")
        with self.assertRaises(KeyError):
            self.reg.update("run_missing", status="running")

    def test_children_and_tree(self):
        root = self.reg.create(parent_id=None, role="root", brief="r")
        a = self.reg.create(parent_id=root.id, role="scout", brief="a", depth=1)
        b = self.reg.create(parent_id=root.id, role="verifier", brief="b", depth=1)
        grand = self.reg.create(parent_id=a.id, role="worker", brief="g", depth=2)
        self.assertEqual({r.id for r in self.reg.children_of(root.id)}, {a.id, b.id})
        tree = self.reg.tree(root.id)
        self.assertEqual(len(tree), 3)
        self.assertEqual(tree[0].id, a.id)  # created first -> first in BFS
        self.assertIn(grand.id, {r.id for r in tree})

    def test_cancel(self):
        run = self.reg.create(parent_id=None, role="worker", brief="b")
        self.assertEqual(self.reg.cancel(run.id).status, "cancelled")
        self.assertEqual(self.reg.cancel(run.id).status, "cancelled")  # idempotent

    def test_persistence_across_instances(self):
        run = self.reg.create(parent_id=None, role="worker", brief="b")
        other = ChildRunRegistry(path=self.path)
        self.assertEqual(other.get(run.id).id, run.id)

    def test_allow_writes_roundtrip(self):
        run = self.reg.create(parent_id=None, role="worker", brief="b", allow_writes=True)
        self.assertTrue(self.reg.get(run.id).allow_writes)
        plain = self.reg.create(parent_id=None, role="worker", brief="b")
        self.assertFalse(self.reg.get(plain.id).allow_writes)


if __name__ == "__main__":
    unittest.main()
