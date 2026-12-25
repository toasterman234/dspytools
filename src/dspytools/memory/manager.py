"""FalkorDB-backed memory manager for dspytools.

Provides persistent agent memory with entity extraction, deduplication,
and semantic search via FalkorDB native vector index (db.idx.vector.queryNodes)
+ graph entity/tag traversal.

No mem0 dependency (incompatible with v2). No Redis FT.SEARCH dependency
(FalkorDB container lacks RediSearch module).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import time
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Self

import numpy as np

from dspytools.config.settings import config_dir, embedder_dimension
from dspytools.core._embedder import get_embedder
from dspytools.core.errors import ServiceUnavailableError
from dspytools.core.logging_config import get_logger
from dspytools.core.retry import call_with_retry
from dspytools.graph.client import get_graph_client

_log = get_logger(__name__)

#: Embedder retry policy for best-effort memory capture. Under load the
#: embedding server can briefly refuse connections; a few short retries ride
#: that out, and a final failure degrades to an unembedded memory instead of
#: losing the write.
_EMBED_MAX_RETRIES = 2
_EMBED_BASE_DELAY = 0.25
_EMBED_MAX_DELAY = 2.0
#: Memories kept for re-embedding after the embedder recovers (process-local).
_MAX_PENDING_EMBEDDINGS = 50


class _SQLiteFallback:
    """Best-effort SQLite memory store used when FalkorDB is unavailable.

    Mirrors the Memory node fields (id, content, hash, user_id, agent_id,
    run_id, metadata, created_at, updated_at) plus entity/tag link tables.
    Supports keyword-scored search so natural-language queries recall memories
    even without an embedding server.
    """

    def __init__(self, db_path: Path | None = None) -> None:
        self.path = db_path or (config_dir() / "memory" / "memory.db")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                content TEXT NOT NULL,
                hash TEXT NOT NULL,
                user_id TEXT NOT NULL,
                agent_id TEXT,
                run_id TEXT,
                metadata TEXT,
                embedding TEXT,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_memories_user ON memories(user_id, created_at);
            CREATE INDEX IF NOT EXISTS idx_memories_hash ON memories(hash, user_id);
            CREATE TABLE IF NOT EXISTS memory_entities (
                memory_id TEXT NOT NULL,
                name TEXT NOT NULL,
                type TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_mem_entities_id ON memory_entities(memory_id);
            CREATE TABLE IF NOT EXISTS memory_tags (
                memory_id TEXT NOT NULL,
                name TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_mem_tags_id ON memory_tags(memory_id);
            """
        )
        self._conn.commit()

    def add(
        self,
        content: str,
        user_id: str,
        agent_id: str | None,
        run_id: str | None,
        metadata: dict | None,
    ) -> dict:
        content_hash = MemoryManager._content_hash(content)
        row = self._conn.execute(
            "SELECT id FROM memories WHERE hash = ? AND user_id = ? LIMIT 1",
            (content_hash, user_id),
        ).fetchone()
        now = time.time()
        if row is not None:
            return {
                "id": row[0],
                "deduplicated": True,
                "content": content,
                "embedded": False,
                "entities": [],
                "tags": [],
                "backend": "sqlite",
            }
        memory_id = str(uuid.uuid4())[:12]
        self._conn.execute(
            """INSERT INTO memories
               (id, content, hash, user_id, agent_id, run_id, metadata,
                embedding, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?, ?)""",
            (
                memory_id,
                content,
                content_hash,
                user_id,
                agent_id or "",
                run_id or "",
                json.dumps(metadata or {}),
                now,
                now,
            ),
        )
        entities = MemoryManager._extract_entities(content)
        tags = MemoryManager._extract_tags(content)
        for name, etype in entities:
            self._conn.execute(
                "INSERT INTO memory_entities (memory_id, name, type) VALUES (?, ?, ?)",
                (memory_id, name, etype),
            )
        for name in tags:
            self._conn.execute(
                "INSERT INTO memory_tags (memory_id, name) VALUES (?, ?)",
                (memory_id, name),
            )
        self._conn.commit()
        return {
            "id": memory_id,
            "deduplicated": False,
            "content": content,
            "embedded": False,
            "entities": [e[0] for e in entities],
            "tags": tags,
            "backend": "sqlite",
        }

    def search(
        self,
        query: str,
        user_id: str,
        agent_id: str | None,
        limit: int,
    ) -> list[dict]:
        q_clean = query.strip().lower()
        if not q_clean:
            return []
        params: list[object] = [user_id]
        sql = (
            "SELECT id, content, created_at, metadata FROM memories "
            "WHERE user_id = ?"
        )
        if agent_id:
            sql += " AND agent_id = ?"
            params.append(agent_id)
        sql += " ORDER BY created_at DESC LIMIT 500"
        rows = self._conn.execute(sql, params).fetchall()

        tokens = [t for t in re.findall(r"[a-z0-9_-]+", q_clean) if len(t) >= 2]
        scored: list[tuple[float, float, dict]] = []
        for mid, content, created_at, meta_raw in rows:
            c_lower = content.lower()
            score = 0.0
            if q_clean in c_lower:
                score = 1.0
            elif tokens:
                hits = sum(1 for t in tokens if t in c_lower)
                if hits > 0:
                    score = round(0.8 * (hits / len(tokens)), 4)
            if score > 0.0:
                scored.append(
                    (
                        score,
                        float(created_at),
                        {
                            "id": mid,
                            "memory": content,
                            "user_id": user_id,
                            "created_at": created_at,
                            "metadata": json.loads(meta_raw) if meta_raw else {},
                            "score": score,
                            "source": "sqlite",
                        },
                    )
                )
        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return [item[2] for item in scored[:limit]]

    def get_all(
        self,
        user_id: str,
        agent_id: str | None,
    ) -> list[dict]:
        params: list[object] = [user_id]
        sql = "SELECT id, content, created_at, metadata FROM memories WHERE user_id = ?"
        if agent_id:
            sql += " AND agent_id = ?"
            params.append(agent_id)
        sql += " ORDER BY created_at DESC"
        rows = self._conn.execute(sql, params).fetchall()
        return [
            {
                "id": r[0],
                "memory": r[1],
                "user_id": user_id,
                "created_at": r[2],
                "metadata": json.loads(r[3]) if r[3] else {},
            }
            for r in rows
        ]

    def get(self, memory_id: str) -> dict | None:
        row = self._conn.execute(
            "SELECT id, content, user_id, created_at, metadata FROM memories WHERE id = ?",
            (memory_id,),
        ).fetchone()
        if row is None:
            return None
        return {
            "id": row[0],
            "memory": row[1],
            "user_id": row[2],
            "created_at": row[3],
            "metadata": json.loads(row[4]) if row[4] else {},
        }

    def update(self, memory_id: str, content: str) -> dict:
        now = time.time()
        new_hash = MemoryManager._content_hash(content)
        self._conn.execute(
            "UPDATE memories SET content = ?, hash = ?, updated_at = ? WHERE id = ?",
            (content, new_hash, now, memory_id),
        )
        self._conn.execute("DELETE FROM memory_entities WHERE memory_id = ?", (memory_id,))
        self._conn.execute("DELETE FROM memory_tags WHERE memory_id = ?", (memory_id,))
        for name, etype in MemoryManager._extract_entities(content):
            self._conn.execute(
                "INSERT INTO memory_entities (memory_id, name, type) VALUES (?, ?, ?)",
                (memory_id, name, etype),
            )
        for name in MemoryManager._extract_tags(content):
            self._conn.execute(
                "INSERT INTO memory_tags (memory_id, name) VALUES (?, ?)",
                (memory_id, name),
            )
        self._conn.commit()
        return {"id": memory_id, "updated": True}

    def delete(self, memory_id: str) -> dict:
        self._conn.execute("DELETE FROM memory_entities WHERE memory_id = ?", (memory_id,))
        self._conn.execute("DELETE FROM memory_tags WHERE memory_id = ?", (memory_id,))
        self._conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        self._conn.commit()
        return {"id": memory_id, "deleted": True}

    def delete_all(self, user_id: str, agent_id: str | None) -> dict:
        params: list[object] = [user_id]
        where = "WHERE user_id = ?"
        if agent_id:
            where += " AND agent_id = ?"
            params.append(agent_id)
        ids = [
            r[0]
            for r in self._conn.execute(f"SELECT id FROM memories {where}", params).fetchall()
        ]
        if ids:
            placeholders = ",".join("?" for _ in ids)
            self._conn.execute(
                f"DELETE FROM memory_entities WHERE memory_id IN ({placeholders})", ids
            )
            self._conn.execute(
                f"DELETE FROM memory_tags WHERE memory_id IN ({placeholders})", ids
            )
            self._conn.execute(f"DELETE FROM memories {where}", params)
            self._conn.commit()
        return {"deleted": len(ids)}

    def reset(self) -> None:
        self._conn.execute("DELETE FROM memory_entities")
        self._conn.execute("DELETE FROM memory_tags")
        self._conn.execute("DELETE FROM memories")
        self._conn.commit()

    def stats(self, user_id: str) -> dict:
        mem_cnt = self._conn.execute(
            "SELECT COUNT(*) FROM memories WHERE user_id = ?", (user_id,)
        ).fetchone()[0]
        ent_cnt = self._conn.execute(
            """SELECT COUNT(DISTINCT e.name)
               FROM memory_entities e
               JOIN memories m ON m.id = e.memory_id
               WHERE m.user_id = ?""",
            (user_id,),
        ).fetchone()[0]
        tag_cnt = self._conn.execute(
            """SELECT COUNT(DISTINCT t.name)
               FROM memory_tags t
               JOIN memories m ON m.id = t.memory_id
               WHERE m.user_id = ?""",
            (user_id,),
        ).fetchone()[0]
        return {
            "user_id": user_id,
            "total_memories": mem_cnt,
            "total_entities": ent_cnt,
            "total_tags": tag_cnt,
            "backend": "sqlite",
        }

    def close(self) -> None:
        try:
            self._conn.close()
        except Exception:  # noqa: BLE001, S110 - close is best-effort
            pass


class MemoryManager:
    """Singleton memory manager using FalkorDB graph + native vector index.

    Graph schema:
      (:Memory {id, content, hash, user_id, agent_id, run_id, embedding, created_at, updated_at})
      (:Entity {name, type}) -[:MENTIONED_IN]-> (:Memory)
      (:Memory)-[:TAGGED]-> (:Tag {name})

    Vector index on Memory.embedding provides O(log N) semantic search
    via db.idx.vector.queryNodes. Score = distance (lower = more similar).

    Provides: add, add_batch, search (semantic + graph), get, update, delete, dedup.
    """

    _instance: MemoryManager | None = None

    def __new__(cls) -> Self:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self) -> None:
        if self._initialized:
            return
        self._initialized = True
        self._graph = None
        self._sqlite: _SQLiteFallback | None = None
        self._use_falkordb = True
        self._embedder = None
        #: (memory_id, content) stored without a vector while the embedder was
        #: down; re-embedded on the next successful add.
        self._pending_embedding: list[tuple[str, str]] = []

    def _ensure_init(self) -> None:
        """Lazy-init graph and embedder clients. Creates vector index.

        The embedder is resolved lazily per call (``_embed``) so one failed
        connection cannot poison the singleton for the rest of the process.
        """
        if self._graph is None and self._sqlite is None:
            try:
                client = get_graph_client()
                graph = client.graph("memories")
                # Create vector index on Memory nodes (idempotent)
                dim = embedder_dimension()
                client.ensure_vector_index("memories", "Memory", "embedding", dim)
                self._graph = graph
                self._use_falkordb = True
            except Exception as err:  # noqa: BLE001 - degrade cleanly, never lose memory
                _log.warning(
                    "memory_falkordb_unavailable",
                    error=str(err)[:300],
                )
                self._graph = None
                self._sqlite = _SQLiteFallback()
                self._use_falkordb = False

    def _embed(self, text: str) -> list[float] | None:
        """Embed text, or return None when the embedder is unavailable.

        Memory capture is best-effort: transient failures are retried with the
        shared retry taxonomy, then the caller stores the memory without a
        vector (graph search still finds it) instead of losing the write.
        """
        embedder = self._embedder
        if embedder is None:
            try:
                embedder = self._embedder = get_embedder()
            except ImportError:
                raise  # hard dependency: never hide a broken install
            except Exception as err:  # noqa: BLE001 - degrade, never lose the memory
                _log.warning("memory_embedder_unavailable", error=str(err)[:300])
                return None
        try:
            vec = call_with_retry(
                embedder,
                text,
                max_retries=_EMBED_MAX_RETRIES,
                base_delay=_EMBED_BASE_DELAY,
                max_delay=_EMBED_MAX_DELAY,
            )
        except Exception as err:  # noqa: BLE001 - degrade, never lose the memory
            _log.warning(
                "memory_embedding_failed",
                attempts=_EMBED_MAX_RETRIES + 1,
                error=f"{type(err).__name__}: {err}"[:300],
            )
            return None
        return np.asarray(vec).tolist()

    def _store_embedding(self, memory_id: str, vec: list[float]) -> None:
        """Attach a vector to an existing memory node (vector index picks it up)."""
        self._graph.query(
            "MATCH (m:Memory {id: $id}) SET m.embedding = vecf32($vec)",
            {"id": memory_id, "vec": vec},
        )

    def _remember_pending(self, memory_id: str, content: str) -> None:
        # Keep one entry per memory (a later content wins) and bound the list.
        self._pending_embedding = [
            (mid, text) for mid, text in self._pending_embedding if mid != memory_id
        ]
        self._pending_embedding.append((memory_id, content))
        del self._pending_embedding[:-_MAX_PENDING_EMBEDDINGS]

    def _backfill_pending(self) -> None:
        """Re-embed memories stored while the embedder was down.

        Called only after a successful embedding, so a still-down embedder is
        never hammered with retries from this path. Failures keep the entry
        pending instead of failing the current add.
        """
        if not self._pending_embedding:
            return
        remaining: list[tuple[str, str]] = []
        for memory_id, content in self._pending_embedding:
            vec = self._embed(content)
            if vec is None:
                remaining.append((memory_id, content))
                continue
            try:
                self._store_embedding(memory_id, vec)
            except Exception as err:  # noqa: BLE001 - backfill is best-effort
                _log.warning(
                    "memory_backfill_failed",
                    memory_id=memory_id,
                    error=f"{type(err).__name__}: {err}"[:300],
                )
                remaining.append((memory_id, content))
        self._pending_embedding = remaining

    @staticmethod
    def _content_hash(content: str) -> str:
        return hashlib.sha256(content.strip().lower().encode()).hexdigest()[:16]

    @staticmethod
    def _extract_entities(content: str) -> list[tuple[str, str]]:
        words = re.findall(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b", content)
        entities = []
        seen = set()
        for w in words:
            key = w.lower()
            if key not in seen:
                seen.add(key)
                etype = "concept"
                if w.isupper():
                    etype = "acronym"
                elif w.endswith(("tion", "ment", "ity", "ness")):
                    etype = "abstract"
                entities.append((w, etype))
        return entities

    @staticmethod
    def _extract_tags(content: str) -> list[str]:
        words = re.findall(r"\b[a-z]{4,}\b", content.lower())
        stops = {
            "this",
            "that",
            "with",
            "from",
            "have",
            "been",
            "were",
            "they",
            "their",
            "which",
            "about",
            "would",
            "could",
            "should",
            "there",
            "what",
            "when",
            "where",
            "will",
            "does",
            "also",
            "than",
            "into",
            "some",
            "more",
            "other",
            "each",
            "very",
            "just",
        }
        return list(dict.fromkeys(w for w in words if w not in stops))[:10]

    def add(
        self,
        content: str,
        user_id: str = "dspytools",
        agent_id: str | None = None,
        run_id: str | None = None,
        metadata: dict | None = None,
        embed: bool = True,
    ) -> dict:
        """Add a memory with deduplication, entity extraction, and embedding.

        embed=False stores the memory immediately without calling the
        embedder (the node is left unembedded for a later embed_memory
        backfill). Default True keeps the synchronous behavior.
        """
        return self._add_single(content, user_id, agent_id, run_id, metadata, embed=embed)

    def add_batch(
        self,
        entries: list[dict],
        user_id: str = "dspytools",
    ) -> list[dict]:
        """Add multiple memories in batch.

        Each entry supports: content, agent_id, run_id, metadata.
        Uses shared embedder once per unique content hash.
        """
        results = []
        for entry in entries:
            result = self._add_single(
                content=entry["content"],
                user_id=user_id,
                agent_id=entry.get("agent_id"),
                run_id=entry.get("run_id"),
                metadata=entry.get("metadata"),
            )
            results.append(result)
        return results

    def _add_single(
        self,
        content: str,
        user_id: str,
        agent_id: str | None,
        run_id: str | None,
        metadata: dict | None,
        embed: bool = True,
    ) -> dict:
        """Internal single-memory add with dedup + entity + vector."""
        self._ensure_init()
        if self._sqlite is not None and self._graph is None:
            assert self._sqlite is not None
            return self._sqlite.add(content, user_id, agent_id, run_id, metadata)
        if self._graph is None:
            raise ServiceUnavailableError("memory", "FalkorDB not initialized")
        content_hash = self._content_hash(content)

        # Dedup
        dedup = self._graph.query(
            "MATCH (m:Memory {hash: $hash, user_id: $user_id}) "
            "RETURN m.id AS id, m.embedding IS NULL AS needs_embedding LIMIT 1",
            {"hash": content_hash, "user_id": user_id},
        )
        if dedup.result_set:
            memory_id, needs_embedding = dedup.result_set[0][0], dedup.result_set[0][1]
            embedded = not needs_embedding
            if needs_embedding and embed:
                # Heal a duplicate stored while the embedder was down.
                vec = self._embed(content)
                if vec is not None:
                    self._store_embedding(memory_id, vec)
                    embedded = True
                    self._backfill_pending()
            return {
                "id": memory_id,
                "deduplicated": True,
                "content": content,
                "embedded": embedded,
            }

        memory_id = str(uuid.uuid4())[:12]
        now = time.time()

        # Create Memory node with embedding via vecf32()
        vec = self._embed(content) if embed else None
        if vec is not None:
            self._backfill_pending()
            self._graph.query(
                """CREATE (m:Memory {
                    id: $id, content: $content, hash: $hash,
                    user_id: $user_id, agent_id: $agent_id, run_id: $run_id,
                    metadata: $metadata, created_at: $created_at, updated_at: $updated_at,
                    embedding: vecf32($vec)
                })""",
                {
                    "id": memory_id,
                    "content": content,
                    "hash": content_hash,
                    "user_id": user_id,
                    "agent_id": agent_id or "",
                    "run_id": run_id or "",
                    "metadata": json.dumps(metadata or {}),
                    "created_at": now,
                    "updated_at": now,
                    "vec": vec,
                },
            )
        else:
            if embed:
                self._remember_pending(memory_id, content)
            self._graph.query(
                """CREATE (m:Memory {
                    id: $id, content: $content, hash: $hash,
                    user_id: $user_id, agent_id: $agent_id, run_id: $run_id,
                    metadata: $metadata, created_at: $created_at, updated_at: $updated_at
                })""",
                {
                    "id": memory_id,
                    "content": content,
                    "hash": content_hash,
                    "user_id": user_id,
                    "agent_id": agent_id or "",
                    "run_id": run_id or "",
                    "metadata": json.dumps(metadata or {}),
                    "created_at": now,
                    "updated_at": now,
                },
            )

        # Extract entities and tags once (avoid double extraction)
        entities = self._extract_entities(content)
        tags = self._extract_tags(content)

        # Batch-link entities via UNWIND (1 query instead of N)
        if entities:
            self._graph.query(
                """UNWIND $entities AS ent
                   MERGE (e:Entity {name: ent.name, type: ent.type})
                   WITH e MATCH (m:Memory {id: $memory_id})
                   MERGE (e)-[:MENTIONED_IN]->(m)""",
                {
                    "entities": [{"name": n, "type": t} for n, t in entities],
                    "memory_id": memory_id,
                },
            )

        # Batch-link tags via UNWIND (1 query instead of N)
        if tags:
            self._graph.query(
                """UNWIND $tags AS tag_name
                   MERGE (t:Tag {name: tag_name})
                   WITH t MATCH (m:Memory {id: $memory_id})
                   MERGE (m)-[:TAGGED]->(t)""",
                {"tags": tags, "memory_id": memory_id},
            )

        return {
            "id": memory_id,
            "deduplicated": False,
            "content": content,
            "embedded": vec is not None,
            "entities": [e[0] for e in entities],
            "tags": tags,
        }

    def embed_memory(self, memory_id: str) -> bool:
        """Compute and attach the embedding for one stored memory.

        Used by the detached backfill process after an embed=False add.
        Returns True when the memory has an embedding afterwards.
        """
        self._ensure_init()
        if self._sqlite is not None and self._graph is None:
            row = self._sqlite._conn.execute(
                "SELECT content, embedding FROM memories WHERE id = ?", (memory_id,)
            ).fetchone()
            if row is None:
                return False
            if row[1]:
                return True
            vec = self._embed(row[0])
            if vec is None:
                return False
            self._sqlite._conn.execute(
                "UPDATE memories SET embedding = ? WHERE id = ?",
                (json.dumps(vec), memory_id),
            )
            self._sqlite._conn.commit()
            return True
        if self._graph is None:
            raise ServiceUnavailableError("memory", "FalkorDB not initialized")
        result = self._graph.query(
            "MATCH (m:Memory {id: $id}) RETURN m.content, m.embedding IS NOT NULL",
            {"id": memory_id},
        )
        if not result.result_set:
            return False
        content, has_embedding = result.result_set[0][0], result.result_set[0][1]
        if has_embedding:
            return True
        vec = self._embed(content)
        if vec is None:
            return False
        self._store_embedding(memory_id, vec)
        return True

    def search(
        self,
        query: str,
        user_id: str = "dspytools",
        agent_id: str | None = None,
        limit: int = 10,
    ) -> list[dict]:
        """Search memories by semantic similarity + graph traversal.

        Tier 1: FalkorDB vector index — O(log N) top-k by cosine distance.
        Tier 2: Graph entity/tag traversal — fills remaining slots.
        """
        self._ensure_init()
        if self._sqlite is not None and self._graph is None:
            assert self._sqlite is not None
            return self._sqlite.search(query, user_id, agent_id, limit)
        if self._graph is None:
            raise ServiceUnavailableError("memory", "FalkorDB not initialized")
        results: list[dict] = []
        seen_ids: set[str] = set()

        # Tier 1: FalkorDB native vector similarity
        query_vec = self._embed(query)
        if query_vec is not None:
            vec_results = self._graph.query(
                """CALL db.idx.vector.queryNodes('Memory', 'embedding', $k, vecf32($vec))
                   YIELD node, score
                   WHERE node.user_id = $user_id
                   RETURN node.id, node.content, node.created_at, node.metadata, score
                   ORDER BY score ASC""",
                {"k": limit, "vec": query_vec, "user_id": user_id},
            )
            for row in vec_results.result_set:
                mid = row[0]
                if mid not in seen_ids:
                    seen_ids.add(mid)
                    distance = row[4]
                    results.append(
                        {
                            "id": mid,
                            "memory": row[1],
                            "user_id": user_id,
                            "created_at": row[2],
                            "metadata": json.loads(row[3]) if row[3] else {},
                            "score": round(1.0 - distance, 4),
                            "source": "semantic",
                        }
                    )

        # Tier 2: Graph entity/tag traversal for related memories
        if len(results) < limit:
            graph_results = self._graph.query(
                """MATCH (m:Memory {user_id: $user_id})
                   WHERE NOT m.id IN $seen_ids
                   OPTIONAL MATCH (e:Entity)-[:MENTIONED_IN]->(m)
                   OPTIONAL MATCH (m)-[:TAGGED]->(t:Tag)
                   RETURN m.id AS id, m.content AS content,
                          m.created_at AS created_at, m.metadata AS metadata,
                          collect(DISTINCT e.name) AS entities,
                          collect(DISTINCT t.name) AS tags
                   ORDER BY m.created_at DESC
                   LIMIT $limit""",
                {
                    "user_id": user_id,
                    "seen_ids": list(seen_ids),
                    "limit": limit - len(results),
                },
            )
            for row in graph_results.result_set:
                if row[0] not in seen_ids:
                    seen_ids.add(row[0])
                    results.append(
                        {
                            "id": row[0],
                            "memory": row[1],
                            "user_id": user_id,
                            "created_at": row[2],
                            "metadata": json.loads(row[3]) if row[3] else {},
                            "entities": row[4],
                            "tags": row[5],
                            "score": 0.5,
                            "source": "graph",
                        }
                    )

        return results[:limit]

    def get_all(
        self,
        user_id: str = "dspytools",
        agent_id: str | None = None,
    ) -> list[dict]:
        self._ensure_init()
        if self._sqlite is not None and self._graph is None:
            assert self._sqlite is not None
            return self._sqlite.get_all(user_id, agent_id)
        if self._graph is None:
            raise ServiceUnavailableError("memory", "FalkorDB not initialized")
        result = self._graph.query(
            "MATCH (m:Memory {user_id: $user_id}) RETURN m.id, m.content, m.created_at, m.metadata ORDER BY m.created_at DESC",
            {"user_id": user_id},
        )
        return [
            {
                "id": r[0],
                "memory": r[1],
                "user_id": user_id,
                "created_at": r[2],
                "metadata": json.loads(r[3]) if r[3] else {},
            }
            for r in result.result_set
        ]

    def get(self, memory_id: str) -> dict | None:
        self._ensure_init()
        if self._sqlite is not None and self._graph is None:
            assert self._sqlite is not None
            return self._sqlite.get(memory_id)
        if self._graph is None:
            raise ServiceUnavailableError("memory", "FalkorDB not initialized")
        result = self._graph.query(
            "MATCH (m:Memory {id: $id}) RETURN m.id, m.content, m.user_id, m.created_at, m.metadata",
            {"id": memory_id},
        )
        if result.result_set:
            r = result.result_set[0]
            return {
                "id": r[0],
                "memory": r[1],
                "user_id": r[2],
                "created_at": r[3],
                "metadata": json.loads(r[4]) if r[4] else {},
            }
        return None

    def update(self, memory_id: str, content: str) -> dict:
        self._ensure_init()
        if self._sqlite is not None and self._graph is None:
            assert self._sqlite is not None
            return self._sqlite.update(memory_id, content)
        if self._graph is None:
            raise ServiceUnavailableError("memory", "FalkorDB not initialized")
        now = time.time()
        new_hash = self._content_hash(content)

        self._graph.query(
            "MATCH (m:Memory {id: $id}) SET m.content = $content, m.hash = $hash, m.updated_at = $updated_at",
            {"id": memory_id, "content": content, "hash": new_hash, "updated_at": now},
        )

        # Update embedding on the node; a down embedder must not leave the old
        # content's vector behind (search would return a stale match).
        vec = self._embed(content)
        if vec is not None:
            self._store_embedding(memory_id, vec)
            self._backfill_pending()
        else:
            self._graph.query(
                "MATCH (m:Memory {id: $id}) REMOVE m.embedding", {"id": memory_id}
            )
            self._remember_pending(memory_id, content)

        # Re-extract entities and tags — delete old edges, link new ones
        self._graph.query(
            "MATCH (m:Memory {id: $id})<-[r:MENTIONED_IN]-(e:Entity) DELETE r",
            {"id": memory_id},
        )
        entities = self._extract_entities(content)
        if entities:
            self._graph.query(
                """UNWIND $entities AS ent
                   MERGE (e:Entity {name: ent.name, type: ent.type})
                   WITH e MATCH (m:Memory {id: $memory_id})
                   MERGE (e)-[:MENTIONED_IN]->(m)""",
                {
                    "entities": [{"name": n, "type": t} for n, t in entities],
                    "memory_id": memory_id,
                },
            )

        # Re-link tags
        self._graph.query(
            "MATCH (m:Memory {id: $id})-[r:TAGGED]->(t:Tag) DELETE r",
            {"id": memory_id},
        )
        tags = self._extract_tags(content)
        if tags:
            self._graph.query(
                """UNWIND $tags AS tag
                   MERGE (t:Tag {name: tag})
                   WITH t MATCH (m:Memory {id: $memory_id})
                   MERGE (m)-[:TAGGED]->(t)""",
                {"tags": tags, "memory_id": memory_id},
            )

        return {"id": memory_id, "updated": True}

    def delete(self, memory_id: str) -> dict:
        self._ensure_init()
        if self._sqlite is not None and self._graph is None:
            assert self._sqlite is not None
            return self._sqlite.delete(memory_id)
        if self._graph is None:
            raise ServiceUnavailableError("memory", "FalkorDB not initialized")
        self._graph.query(
            "MATCH (m:Memory {id: $id}) DETACH DELETE m", {"id": memory_id}
        )
        return {"id": memory_id, "deleted": True}

    def delete_all(
        self, user_id: str = "dspytools", agent_id: str | None = None
    ) -> dict:
        self._ensure_init()
        if self._sqlite is not None and self._graph is None:
            assert self._sqlite is not None
            return self._sqlite.delete_all(user_id, agent_id)
        if self._graph is None:
            raise ServiceUnavailableError("memory", "FalkorDB not initialized")
        result = self._graph.query(
            "MATCH (m:Memory {user_id: $user_id}) RETURN count(m)", {"user_id": user_id}
        )
        count = result.result_set[0][0] if result.result_set else 0
        self._graph.query(
            "MATCH (m:Memory {user_id: $user_id}) DETACH DELETE m", {"user_id": user_id}
        )
        return {"deleted": count}

    def history(self, memory_id: str) -> list[dict]:
        mem = self.get(memory_id)
        return [mem] if mem else []

    def reset(self) -> None:
        self._ensure_init()
        if self._sqlite is not None and self._graph is None:
            assert self._sqlite is not None
            self._sqlite.reset()
            return
        if self._graph is None:
            raise ServiceUnavailableError("memory", "FalkorDB not initialized")
        self._graph.query("MATCH (m:Memory) DETACH DELETE m")
        self._graph.query("MATCH (e:Entity) DETACH DELETE e")
        self._graph.query("MATCH (t:Tag) DETACH DELETE t")

    def stats(self, user_id: str = "dspytools") -> dict:
        self._ensure_init()
        if self._sqlite is not None and self._graph is None:
            assert self._sqlite is not None
            return self._sqlite.stats(user_id)
        if self._graph is None:
            raise ServiceUnavailableError("memory", "FalkorDB not initialized")
        # Single query for all counts (was 3 separate queries)
        result = self._graph.query(
            """MATCH (m:Memory {user_id: $user_id})
               OPTIONAL MATCH (e:Entity)-[:MENTIONED_IN]->(m)
               OPTIONAL MATCH (m)-[:TAGGED]->(t:Tag)
               RETURN count(DISTINCT m) AS mem, count(DISTINCT e) AS ent, count(DISTINCT t) AS tag""",
            {"user_id": user_id},
        )
        row = result.result_set[0] if result.result_set else [0, 0, 0]
        return {
            "user_id": user_id,
            "total_memories": row[0],
            "total_entities": row[1],
            "total_tags": row[2],
        }


@lru_cache(maxsize=1)
def get_memory_manager() -> MemoryManager:
    """Get cached MemoryManager singleton."""
    return MemoryManager()


def retrieve_context(
    question: str,
    user_id: str | None = None,
    agent_id: str | None = None,
    limit: int = 5,
) -> str:
    """Return formatted context prefix from retrieved memories, or empty string."""
    uid = user_id or os.environ.get("DSPYTOOLS_MEMORY_USER", "ben")
    try:
        mgr = get_memory_manager()
        results = mgr.search(question, user_id=uid, agent_id=agent_id, limit=limit)
    except Exception:  # noqa: BLE001
        return ""
    if not results:
        return ""
    lines = ["Relevant past context:"]
    for r in results:
        mem = (r.get("memory") or "").replace("\n", " ")[:200]
        lines.append(f"- {mem}")
    return "\n".join(lines)
