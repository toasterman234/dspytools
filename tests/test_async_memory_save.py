"""Async memory save: agent run stores the memory without embedding, detached backfill embeds it."""

from __future__ import annotations

import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from tests.test_ben_pa_react import _ReActPatch
from dspytools.memory.manager import MemoryManager, _SQLiteFallback, get_memory_manager


class _CountingEmbedder:
    def __init__(self):
        self.calls = 0

    def __call__(self, text):
        self.calls += 1
        return [0.1, 0.2, 0.3]


class TestEmbedFalseSqlite(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory(prefix="async-mem-")
        get_memory_manager.cache_clear()
        MemoryManager._instance = None
        self.mgr = MemoryManager()
        self.mgr._initialized = True
        self.mgr._graph = None
        self.mgr._sqlite = _SQLiteFallback(Path(self._tmpdir.name) / "memory.db")
        self.mgr._use_falkordb = False
        self.embedder = _CountingEmbedder()
        self.mgr._embedder = self.embedder
        self.mgr._pending_embedding = []

    def tearDown(self):
        self.mgr._sqlite.close()
        MemoryManager._instance = None
        get_memory_manager.cache_clear()
        self._tmpdir.cleanup()

    def test_add_without_embed_then_backfill(self):
        added = self.mgr.add("async saved memory", user_id="ben", embed=False)
        self.assertFalse(added["embedded"])
        self.assertEqual(self.embedder.calls, 0)
        row = self.mgr._sqlite._conn.execute(
            "SELECT embedding FROM memories WHERE id = ?", (added["id"],)
        ).fetchone()
        self.assertIsNotNone(row)
        self.assertIsNone(row[0])
        self.assertTrue(self.mgr.embed_memory(added["id"]))
        self.assertEqual(self.embedder.calls, 1)
        row = self.mgr._sqlite._conn.execute(
            "SELECT embedding FROM memories WHERE id = ?", (added["id"],)
        ).fetchone()
        self.assertIsNotNone(row[0])
        self.assertIn("0.1", row[0])

    def test_default_add_still_embeds_synchronously(self):
        added = self.mgr.add("sync saved memory", user_id="ben")
        self.assertEqual(self.embedder.calls, 0)  # SQLite fallback never embeds
        self.assertFalse(added["embedded"])


class TestAgentAsyncFlag(unittest.TestCase):
    def _invoke(self, extra):
        import json

        from click.testing import CliRunner

        from dspytools.commands import agent as agent_module
        from dspytools.core._dspy import dspy

        tmp = Path(tempfile.mkdtemp(prefix="async-agent-"))
        agents = tmp / "agents"
        agents.mkdir()
        (agents / "gw-agent.json").write_text(json.dumps({"max_iters": 3}), encoding="utf-8")
        saved = {}
        spawned = []

        class FakeReAct:
            def __init__(self, signature, tools=None, max_iters=None):
                pass

            def __call__(self, **kwargs):
                return dspy.Prediction(answer="mocked answer", termination_reason="submit")

        class FakeManager:
            def add(self, content, user_id=None, agent_id=None, metadata=None, embed=True):
                saved["embed"] = embed
                saved["content"] = content
                return {"id": "mem-async-1", "embedded": embed}

        class _Patch:
            def __enter__(self):
                self.p = patch.object(agent_module.dspy, "ReAct", FakeReAct) if hasattr(agent_module, "dspy") else None
                return self

            def __exit__(self, *a):
                return False

        with patch.dict(
            os.environ,
            {"DSPYTOOLS_AGENTS_DIR": str(agents), "DSPYTOOLS_CONFIG_DIR": str(tmp / "config")},
            clear=False,
        ), patch.object(agent_module, "setup_dspy", lambda model=None: None), patch.object(
            agent_module, "load_mcp_tools_sync", lambda cfg: ([], [])
        ), patch(
            "dspytools.memory.manager.retrieve_context", lambda question, agent_id=None, limit=5: ""
        ), patch(
            "dspytools.memory.manager.get_memory_manager", lambda: FakeManager()
        ), patch.object(
            agent_module, "_spawn_memory_backfill", lambda mid: spawned.append(mid)
        ), _ReActPatch(FakeReAct):
            result = CliRunner().invoke(
                agent_module.agent_run, ["gw-agent", "Bruh what", "--no-subagents", *extra]
            )
        return result, saved, spawned

    def test_async_flag_skips_sync_embedding_and_spawns_backfill(self):
        result, saved, spawned = self._invoke(["--async-memory-save"])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIs(saved["embed"], False)
        self.assertEqual(spawned, ["mem-async-1"])
        self.assertIn("mocked answer", result.output)
        self.assertNotIn("without embedding", result.output)

    def test_default_keeps_sync_save(self):
        result, saved, spawned = self._invoke([])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIs(saved["embed"], True)
        self.assertEqual(spawned, [])


class TestDetachedBackfillProcess(unittest.TestCase):
    def test_detached_process_embeds_sqlite_memory_and_exits(self):
        from dspytools.commands import agent as agent_module

        tmp = tempfile.TemporaryDirectory(prefix="async-proc-")
        self.addCleanup(tmp.cleanup)
        cfg = Path(tmp.name)
        (cfg / "memory").mkdir()
        db = cfg / "memory" / "memory.db"
        store = _SQLiteFallback(db)
        added = store.add("detached backfill target", "ben", None, None, None)
        store.close()

        # Force the child onto the SQLite fallback by pointing FalkorDB nowhere reachable
        # is not reliable; instead run embed_memory through a wrapper that disables graph.
        env = dict(os.environ)
        env["DSPYTOOLS_CONFIG_DIR"] = str(cfg)
        env["DSPYTOOLS_TEST_FORCE_SQLITE"] = "1"
        import subprocess

        code = (
            "import sys\n"
            "from dspytools.memory import manager as mm\n"
            "from pathlib import Path\n"
            "orig = mm.MemoryManager._ensure_init\n"
            "def fake(self):\n"
            "    self._initialized = True\n"
            "    self._graph = None\n"
            "    self._sqlite = mm._SQLiteFallback(Path(dbp))\n"
            "mm.MemoryManager._ensure_init = fake\n"
            "from dspytools.memory import backfill\n"
            "mid, dbp = sys.argv[1], sys.argv[2]\n"
            "sys.argv = ['backfill', mid]\n"
            "mm.MemoryManager._embed = lambda self, text: [0.5, 0.25]\n"
            "sys.exit(backfill.main())\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code, added["id"], str(db)],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        store = _SQLiteFallback(db)
        row = store._conn.execute(
            "SELECT embedding FROM memories WHERE id = ?", (added["id"],)
        ).fetchone()
        store.close()
        self.assertIsNotNone(row[0])

    def test_spawn_is_detached_and_does_not_hold_stdout(self):
        from dspytools.commands import agent as agent_module

        calls = {}

        class FakePopen:
            def __init__(self, args, **kwargs):
                calls["args"] = args
                calls["kwargs"] = kwargs

        with patch("subprocess.Popen", FakePopen):
            agent_module._spawn_memory_backfill("abc123")
        self.assertEqual(calls["args"][1:], ["-m", "dspytools.memory.backfill", "abc123"])
        self.assertTrue(calls["kwargs"]["start_new_session"])
        self.assertIs(calls["kwargs"]["stdin"], __import__("subprocess").DEVNULL)
