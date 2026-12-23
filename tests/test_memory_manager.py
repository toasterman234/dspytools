"""Tests for MemoryManager — entity extraction, tag extraction, content hashing, dedup."""

from __future__ import annotations

import unittest

from dspytools.memory.manager import MemoryManager


class TestContentHash:
    """Tests for MemoryManager._content_hash."""

    def test_hash_is_deterministic(self):
        """Same content always produces the same hash."""
        h1 = MemoryManager._content_hash("Hello World")
        h2 = MemoryManager._content_hash("Hello World")
        assert h1 == h2

    def test_hash_normalizes_case_and_whitespace(self):
        """Hash ignores case and leading/trailing whitespace."""
        assert MemoryManager._content_hash("  Hello  ") == MemoryManager._content_hash(
            "hello"
        )
        assert MemoryManager._content_hash("Hello") == MemoryManager._content_hash(
            "HELLO"
        )

    def test_hash_is_16_chars(self):
        """Content hash is truncated to 16 characters."""
        h = MemoryManager._content_hash("test content")
        assert len(h) == 16

    def test_different_content_different_hash(self):
        """Different content produces different hashes."""
        assert MemoryManager._content_hash("apple") != MemoryManager._content_hash(
            "banana"
        )


class TestEntityExtraction:
    """Tests for MemoryManager._extract_entities."""

    def test_extracts_capitalized_words(self):
        """Capitalized words are extracted as entities."""
        entities = MemoryManager._extract_entities("John went to New York")
        names = [e[0] for e in entities]
        assert "John" in names
        assert "New York" in names

    def test_extracts_multi_word_entities(self):
        """Multi-word capitalized sequences are extracted as single entities."""
        entities = MemoryManager._extract_entities("we visited United States last year")
        names = [e[0] for e in entities]
        assert "United States" in names

    def test_all_caps_not_extracted(self):
        """All-caps acronyms (NASA, FBI) are not matched by the Title Case regex.
        This documents the known limitation — regex expects [A-Z][a-z]+."""
        entities = MemoryManager._extract_entities("NASA launched a rocket")
        names = [e[0] for e in entities]
        # NASA is all-caps, doesn't match [A-Z][a-z]+ pattern
        assert "NASA" not in names

    def test_abstract_suffixes(self):
        """Words ending in -tion/-ment/-ity/-ness are typed as 'abstract'."""
        entities = MemoryManager._extract_entities("The Creation was Invention")
        types = {e[0]: e[1] for e in entities}
        # Both should be abstract type
        assert any(v == "abstract" for v in types.values())

    def test_no_duplicates(self):
        """Duplicate entities are not returned twice."""
        entities = MemoryManager._extract_entities("John likes John")
        names = [e[0] for e in entities]
        assert names.count("John") == 1

    def test_empty_content(self):
        """Empty string returns no entities."""
        assert MemoryManager._extract_entities("") == []


class TestTagExtraction:
    """Tests for MemoryManager._extract_tags."""

    def test_extracts_lowercase_words(self):
        """Tags are lowercase words with 4+ characters."""
        tags = MemoryManager._extract_tags("the quick brown fox jumps")
        assert "quick" in tags
        assert "brown" in tags
        assert "jumps" in tags

    def test_filters_short_words(self):
        """Words shorter than 4 characters are excluded."""
        tags = MemoryManager._extract_tags("cat dog run")
        assert tags == []

    def test_filters_stopwords(self):
        """Common stopwords are excluded."""
        tags = MemoryManager._extract_tags("this that with from have been")
        assert tags == []

    def test_deduplicates(self):
        """Duplicate tags are removed."""
        tags = MemoryManager._extract_tags("hello hello world world")
        assert len(tags) == 2

    def test_max_10_tags(self):
        """At most 10 tags are returned."""
        words = " ".join(f"word{i}" for i in range(20))
        tags = MemoryManager._extract_tags(words)
        assert len(tags) <= 10

    def test_empty_content(self):
        """Empty string returns no tags."""
        assert MemoryManager._extract_tags("") == []


class TestMemoryManagerSingleton:
    """Tests for MemoryManager singleton pattern."""

    def test_singleton_identity(self):
        """MemoryManager is a singleton — same instance."""
        m1 = MemoryManager()
        m2 = MemoryManager()
        assert m1 is m2


# ── Best-effort capture under embedder load ──────────────────────────────
class _FakeResult:
    def __init__(self, rows=()):
        self.result_set = [list(r) for r in rows]


class FakeGraph:
    """Records queries; answers dedup, vector and graph-tier reads."""

    def __init__(self, dedup_rows=(), graph_rows=(), vector_rows=(), fail_on=None):
        self.queries = []
        self.dedup_rows = list(dedup_rows)
        self.graph_rows = list(graph_rows)
        self.vector_rows = list(vector_rows)
        self.fail_on = fail_on

    def query(self, cypher, params=None):
        if self.fail_on and self.fail_on in cypher:
            raise RuntimeError("graph write failed")
        self.queries.append((cypher, params or {}))
        if "MATCH (m:Memory {hash:" in cypher:
            return _FakeResult(self.dedup_rows)
        if "vector.queryNodes" in cypher:
            return _FakeResult(self.vector_rows)
        if "OPTIONAL MATCH (e:Entity)" in cypher:
            return _FakeResult(self.graph_rows)
        return _FakeResult()


class FakeEmbedder:
    """Fails the first ``failures`` calls, then returns a fixed vector."""

    def __init__(self, failures=0, vec=(0.1, 0.2, 0.3)):
        self.failures = failures
        self.calls = 0
        self.vec = list(vec)

    def __call__(self, text):
        self.calls += 1
        if self.calls <= self.failures:
            raise ConnectionError("embedding server unreachable")
        return list(self.vec)


class TestMemoryCaptureResilience(unittest.TestCase):
    """The embedder being down must degrade, never lose a memory write."""

    def setUp(self):
        from unittest.mock import patch

        from dspytools.memory import manager as manager_module

        self.m = MemoryManager()
        self.m._graph = FakeGraph()
        self.m._embedder = None
        self.m._pending_embedding = []
        self.m._initialized = True
        delay = patch.object(manager_module, "_EMBED_BASE_DELAY", 0.0)
        delay.start()
        self.addCleanup(delay.stop)

    def test_embed_retries_transient_failures_then_succeeds(self):
        embedder = FakeEmbedder(failures=2)
        self.m._embedder = embedder
        self.assertEqual(self.m._embed("hello"), [0.1, 0.2, 0.3])
        self.assertEqual(embedder.calls, 3)  # two retries, then success

    def test_embed_returns_none_after_exhausting_retries(self):
        embedder = FakeEmbedder(failures=99)
        self.m._embedder = embedder
        self.assertIsNone(self.m._embed("hello"))
        self.assertEqual(embedder.calls, 3)

    def test_add_persists_without_vector_when_embedder_down(self):
        self.m._embedder = FakeEmbedder(failures=99)
        out = self.m.add("agent run [x] Q: q -> a")
        self.assertFalse(out["embedded"])
        self.assertEqual(len(self.m._pending_embedding), 1)
        creates = [q for q, _ in self.m._graph.queries if "CREATE (m:Memory" in q]
        self.assertTrue(creates)
        self.assertNotIn("vecf32", creates[0])  # stored, just unembedded

    def test_add_backfills_pending_after_recovery(self):
        self.m._embedder = FakeEmbedder(failures=99)
        first = self.m.add("first memory")
        self.m._embedder = FakeEmbedder()  # embedder recovered
        second = self.m.add("second memory")
        self.assertTrue(second["embedded"])
        self.assertEqual(self.m._pending_embedding, [])
        healed = [
            params.get("id")
            for query, params in self.m._graph.queries
            if "SET m.embedding" in query
        ]
        self.assertIn(first["id"], healed)

    def test_dedup_heals_unembedded_duplicate(self):
        self.m._graph = FakeGraph(dedup_rows=[("mem-existing", True)])
        self.m._embedder = FakeEmbedder()
        out = self.m.add("same content")
        self.assertTrue(out["deduplicated"])
        self.assertTrue(out["embedded"])
        healed = [
            params.get("id")
            for query, params in self.m._graph.queries
            if "SET m.embedding" in query
        ]
        self.assertIn("mem-existing", healed)

    def test_update_removes_stale_embedding_when_embedder_down(self):
        self.m._embedder = FakeEmbedder(failures=99)
        self.m.update("mem-1", "rewritten content")
        self.assertTrue(
            any("REMOVE m.embedding" in query for query, _ in self.m._graph.queries)
        )
        self.assertEqual(len(self.m._pending_embedding), 1)

    def test_backfill_failure_keeps_pending_and_does_not_fail_add(self):
        self.m._embedder = FakeEmbedder(failures=99)
        first = self.m.add("first memory")
        self.m._graph.fail_on = "SET m.embedding"
        self.m._embedder = FakeEmbedder()
        out = self.m.add("second memory")  # backfill fails, the add still succeeds
        self.assertTrue(out["embedded"])
        self.assertEqual([mid for mid, _ in self.m._pending_embedding], [first["id"]])

    def test_search_degrades_to_graph_tier_when_embedder_down(self):
        self.m._graph = FakeGraph(
            graph_rows=[["m1", "stored memory", 1.0, "{}", [], []]]
        )
        self.m._embedder = FakeEmbedder(failures=99)
        results = self.m.search("anything")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["source"], "graph")
        self.assertFalse(
            any("vector.queryNodes" in query for query, _ in self.m._graph.queries)
        )
