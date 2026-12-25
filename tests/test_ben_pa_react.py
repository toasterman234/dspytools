"""Focused tests for ben-pa-react prompt, signature, and SQLite memory fallback."""

from __future__ import annotations

import os
import unittest
from pathlib import Path
from unittest.mock import patch

from dspytools.memory import manager as manager_module
from dspytools.memory.manager import (
    MemoryManager,
    _SQLiteFallback,
    get_memory_manager,
    retrieve_context,
)
from dspytools.prompts import (
    PROMPT_ID,
    PROMPT_TEXT,
    PROMPT_VERSION,
    PersonalAssistantSignature,
    load_discord_adapter,
    load_prompt,
)


class TestPromptLoader(unittest.TestCase):
    def test_loads_approved_ben_pa_react(self):
        text, prompt_id, version = load_prompt()
        self.assertEqual(prompt_id, "ben-pa-react")
        self.assertEqual(version, "v1.0.0")
        self.assertTrue(text.startswith("You are Ben's personal assistant."))
        self.assertIn("Never print, repeat, or send a secret", text)
        self.assertNotIn("prompt_id:", text)
        self.assertNotIn("<!-- discord-adapter -->", text)
        self.assertNotIn("Channel: Discord.", text)
        self.assertEqual(PROMPT_ID, "ben-pa-react")
        self.assertEqual(PROMPT_VERSION, "v1.0.0")
        self.assertEqual(PROMPT_TEXT, text)

    def test_discord_adapter_text(self):
        adapter = load_discord_adapter()
        self.assertEqual(
            adapter,
            'Channel: Discord. Keep the reply to 3 sentences or fewer unless Ben asks for detail. '
            'End with one line: source: <what you used, or "none - unverified">. '
            "Ping Ben only when it matters.",
        )


class TestPersonalAssistantSignature(unittest.TestCase):
    def test_fields_and_instructions(self):
        fields = set(PersonalAssistantSignature.model_fields)
        self.assertTrue({"memory_context", "question", "answer"} <= fields)
        instructions = PersonalAssistantSignature.instructions
        self.assertIn("You are Ben's personal assistant.", instructions)
        self.assertNotIn("Channel: Discord.", instructions)


class _FallbackCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.id().replace(".", "_"))
        # Use a real temp dir supplied by the test runner via env override.
        import tempfile
        self._tmpdir = tempfile.TemporaryDirectory(prefix="benpa-mem-")
        self.db = Path(self._tmpdir.name) / "memory.db"
        get_memory_manager.cache_clear()
        MemoryManager._instance = None
        self.mgr = MemoryManager()
        self.mgr._initialized = True
        self.mgr._graph = None
        self.mgr._sqlite = _SQLiteFallback(self.db)
        self.mgr._use_falkordb = False
        self.mgr._embedder = None
        self.mgr._pending_embedding = []

    def tearDown(self):
        sqlite = getattr(self.mgr, "_sqlite", None)
        if sqlite is not None:
            sqlite.close()
        MemoryManager._instance = None
        get_memory_manager.cache_clear()
        self._tmpdir.cleanup()


class TestSQLiteFallback(_FallbackCase):
    def test_round_trip_crud_search_stats_and_default_user(self):
        added = self.mgr.add(
            "Ben prefers FalkorDB on a separate port",
            user_id="ben",
        )
        self.assertEqual(added["backend"], "sqlite")
        self.assertFalse(added["deduplicated"])
        dup = self.mgr.add("Ben prefers FalkorDB on a separate port", user_id="ben")
        self.assertTrue(dup["deduplicated"])
        self.assertEqual(dup["id"], added["id"])

        hits = self.mgr.search("FalkorDB port", user_id="ben")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["id"], added["id"])
        self.assertEqual(hits[0]["source"], "sqlite")

        got = self.mgr.get(added["id"])
        self.assertIsNotNone(got)
        self.assertIn("FalkorDB", got["memory"])

        updated = self.mgr.update(added["id"], "Ben prefers SQLite fallback for now")
        self.assertTrue(updated["updated"])
        self.assertIn("SQLite", self.mgr.get(added["id"])["memory"])

        all_rows = self.mgr.get_all(user_id="ben")
        self.assertEqual(len(all_rows), 1)

        stats = self.mgr.stats(user_id="ben")
        self.assertEqual(stats["total_memories"], 1)
        self.assertEqual(stats["backend"], "sqlite")

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("DSPYTOOLS_MEMORY_USER", None)
            ctx = retrieve_context("SQLite fallback")
        self.assertIn("Relevant past context:", ctx)
        self.assertIn("SQLite fallback", ctx)

        # A memory stored under dspytools must not be recalled by the default ben user.
        self.mgr.add("secret note stored under dspytools user", user_id="dspytools")
        ctx_other = retrieve_context("secret note stored")
        self.assertNotIn("dspytools user", ctx_other)

        deleted = self.mgr.delete(added["id"])
        self.assertTrue(deleted["deleted"])
        self.assertIsNone(self.mgr.get(added["id"]))

        self.mgr.add("one", user_id="ben")
        self.mgr.add("two", user_id="ben")
        removed = self.mgr.delete_all(user_id="ben")
        self.assertGreaterEqual(removed["deleted"], 1)
        self.assertEqual(self.mgr.get_all(user_id="ben"), [])

        self.mgr.add("reset me", user_id="ben")
        self.mgr.reset()
        self.assertEqual(self.mgr.stats(user_id="ben")["total_memories"], 0)

    def test_ensure_init_falls_back_when_graph_unavailable(self):
        self.mgr._sqlite.close()
        self.mgr._sqlite = None
        self.mgr._graph = None
        self.mgr._use_falkordb = True

        def boom():
            raise ConnectionError("redis unavailable")

        with patch.object(manager_module, "get_graph_client", side_effect=boom), patch.object(
            manager_module, "_SQLiteFallback", lambda db_path=None: _SQLiteFallback(self.db)
        ):
            self.mgr._ensure_init()
        self.assertIsNone(self.mgr._graph)
        self.assertIsNotNone(self.mgr._sqlite)
        self.assertFalse(self.mgr._use_falkordb)
        saved = self.mgr.add("fallback write", user_id="ben")
        self.assertEqual(saved["backend"], "sqlite")
        self.assertEqual(Path(self.mgr._sqlite.path), self.db)


class TestBackfillStillPresent(unittest.TestCase):
    def test_pending_embedding_backfill_methods_exist(self):
        self.assertTrue(hasattr(MemoryManager, "_backfill_pending"))
        self.assertTrue(hasattr(MemoryManager, "_remember_pending"))
        mgr = MemoryManager()
        self.assertTrue(hasattr(mgr, "_pending_embedding"))



class _ReActPatch:
    def __init__(self, fake):
        self.fake = fake
        self.module = None

    def __enter__(self):
        import dspy as real_dspy
        self.module = real_dspy
        self.original = real_dspy.ReAct
        real_dspy.ReAct = self.fake
        return self.fake

    def __exit__(self, *exc):
        self.module.ReAct = self.original
        return False


class TestAgentWiring(unittest.TestCase):
    """Mocked agent run: signature, memory_context, prompt id, and memory save."""

    def test_agent_run_uses_signature_and_memory_context(self):
        import json
        import tempfile

        from click.testing import CliRunner

        from dspytools.commands import agent as agent_module
        from dspytools.core._dspy import dspy

        tmp = Path(tempfile.mkdtemp(prefix="benpa-agent-"))
        agents = tmp / "agents"
        agents.mkdir()
        (agents / "gw-agent.json").write_text(
            json.dumps({"name": "gw-agent", "max_iters": 3}), encoding="utf-8"
        )
        seen = {}

        class FakeReAct:
            def __init__(self, signature, tools=None, max_iters=None):
                seen["signature"] = signature
                seen["tools"] = tools

            def __call__(self, **kwargs):
                seen["kwargs"] = kwargs
                return dspy.Prediction(answer="mocked answer", termination_reason="submit")

        saved = {}

        class FakeManager:
            def add(self, content, user_id=None, agent_id=None, metadata=None):
                saved["content"] = content
                saved["user_id"] = user_id
                return {"id": "x", "embedded": True}

        env = {
            "DSPYTOOLS_AGENTS_DIR": str(agents),
            "DSPYTOOLS_CONFIG_DIR": str(tmp / "config"),
        }
        with patch.dict(os.environ, env, clear=False), patch.object(
            agent_module, "setup_dspy", lambda model=None: None
        ), patch.object(
            agent_module, "load_mcp_tools_sync", lambda cfg: ([], [])
        ), _ReActPatch(FakeReAct), patch(
            "dspytools.memory.manager.retrieve_context",
            lambda question, agent_id=None, limit=5: "Relevant past context:\n- remembered fact",
        ), patch(
            "dspytools.memory.manager.get_memory_manager", lambda: FakeManager()
        ):
            os.environ.pop("DSPYTOOLS_MEMORY_USER", None)
            result = CliRunner().invoke(
                agent_module.agent_run,
                ["gw-agent", "what did we decide", "--no-subagents"],
            )
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIs(seen["signature"], PersonalAssistantSignature)
        self.assertEqual(seen["kwargs"]["question"], "what did we decide")
        self.assertIn("remembered fact", seen["kwargs"]["memory_context"])
        self.assertIn("Prompt: ben-pa-react v1.0.0", result.output)
        self.assertIn("mocked answer", result.output)
        self.assertEqual(saved["user_id"], "ben")
        self.assertIn("Q: what did we decide", saved["content"])
        self.assertFalse((Path.home() / ".config" / "dspytools" / "memory" / "benpa-marker").exists())

    def test_broken_memory_does_not_crash_agent_run(self):
        import json
        import tempfile

        from click.testing import CliRunner

        from dspytools.commands import agent as agent_module
        from dspytools.core._dspy import dspy

        tmp = Path(tempfile.mkdtemp(prefix="benpa-agent-"))
        agents = tmp / "agents"
        agents.mkdir()
        (agents / "gw-agent.json").write_text(json.dumps({"max_iters": 3}), encoding="utf-8")
        seen = {}

        class FakeReAct:
            def __init__(self, signature, tools=None, max_iters=None):
                seen["signature"] = signature

            def __call__(self, **kwargs):
                seen["kwargs"] = kwargs
                return dspy.Prediction(answer="still answered", termination_reason="submit")

        def boom(*args, **kwargs):
            raise RuntimeError("memory broken")

        class FakeManager:
            def add(self, *args, **kwargs):
                raise RuntimeError("save broken")

        with patch.dict(
            os.environ,
            {"DSPYTOOLS_AGENTS_DIR": str(agents), "DSPYTOOLS_CONFIG_DIR": str(tmp / "config")},
            clear=False,
        ), patch.object(agent_module, "setup_dspy", lambda model=None: None), patch.object(
            agent_module, "load_mcp_tools_sync", lambda cfg: ([], [])
        ), _ReActPatch(FakeReAct), patch(
            "dspytools.memory.manager.retrieve_context", boom
        ), patch("dspytools.memory.manager.get_memory_manager", lambda: FakeManager()):
            result = CliRunner().invoke(
                agent_module.agent_run, ["gw-agent", "hello", "--no-subagents"]
            )
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(seen["kwargs"]["memory_context"], "")
        self.assertIn("still answered", result.output)

if __name__ == "__main__":
    unittest.main()


class TestDiscordMemoryQuestion(unittest.TestCase):
    def test_strips_instruction_and_history_wrapper(self):
        from dspytools.commands.agent import _memory_question

        wrapped = (
            "Channel: Discord. Keep the reply short.\n\n"
            "Prior chat context:\nFrozo915: Add to task board\n\n"
            "[CURRENT MESSAGE FROM BEN]\nAye boy wake yo ass up\n[END CURRENT MESSAGE]"
        )
        self.assertEqual(_memory_question(wrapped), "Aye boy wake yo ass up")

    def test_leaves_plain_question_unchanged(self):
        from dspytools.commands.agent import _memory_question

        self.assertEqual(_memory_question("yo wake up"), "yo wake up")
