"""Persistent Semantic & Episodic Agent Memory Store (PostgreSQL pgvector HNSW + SQLite parity).

Uses 256-dim normalized Amazon Titan Embeddings V2 vectors stored in `data/memory_embeddings.json`
and mirrored into PostgreSQL (`vector(256)` HNSW index) when `DATABASE_URL` is configured, or
SQLite (`agent_memories`, `harness_runs`, `eval_results`) for local/CI/Lambda parity.
"""

from __future__ import annotations

import json
import math
import os
import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from backend.app.bedrock_client import BedrockRuntimeAdapter
from backend.app.schemas import MemoryRecord

try:
    import psycopg
    PSYCOPG_AVAILABLE = True
except ImportError:  # pragma: no cover
    PSYCOPG_AVAILABLE = False
    psycopg = None  # type: ignore[assignment]


REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_MEMORIES_PATH = REPO_ROOT / "data" / "workspace_memories.json"
DEFAULT_EMBEDDINGS_PATH = REPO_ROOT / "data" / "memory_embeddings.json"


def cosine_similarity(a: List[float], b: List[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _tokenize(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9_./:-]+", text.lower())
        if len(tok) >= 2
    }


def lexical_overlap_score(query: str, content: str, tags: List[str]) -> float:
    q_toks = _tokenize(query)
    if not q_toks:
        return 0.0
    doc_toks = _tokenize(content + " " + " ".join(tags))
    overlap = len(q_toks & doc_toks)
    return overlap / max(1.0, math.sqrt(len(q_toks) * max(1, len(doc_toks))))


class AgentMemoryStore:
    """Dual-backend persistent agent memory store (PostgreSQL pgvector HNSW / SQLite)."""

    def __init__(
        self,
        *,
        database_url: Optional[str] = None,
        sqlite_path: Optional[str] = None,
        memories_path: Path = DEFAULT_MEMORIES_PATH,
        embeddings_path: Path = DEFAULT_EMBEDDINGS_PATH,
        bedrock_adapter: Optional[BedrockRuntimeAdapter] = None,
    ) -> None:
        self.database_url = database_url or os.getenv("DATABASE_URL")
        self.memories_path = memories_path
        self.embeddings_path = embeddings_path
        self.bedrock = bedrock_adapter or BedrockRuntimeAdapter()
        self.backend = "sqlite"
        self.sqlite_path = sqlite_path or os.getenv(
            "HARNESS_SQLITE_PATH",
            "/tmp/agent_harness_memory.db" if os.getenv("AWS_LAMBDA_FUNCTION_NAME") else str(REPO_ROOT / ".harness_local.db"),
        )
        self._query_embed_cache: Dict[str, List[float]] = {}
        self._embeddings_by_id: Dict[str, List[float]] = self._load_cached_embeddings()
        self._init_storage()
        self._seed_default_memories()

    def _load_cached_embeddings(self) -> Dict[str, List[float]]:
        if not self.embeddings_path.exists():
            return {}
        try:
            raw = json.loads(self.embeddings_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and "embeddings" in raw:
                return {k: [float(v) for v in vec] for k, vec in raw["embeddings"].items()}
            if isinstance(raw, dict):
                return {k: [float(v) for v in vec] for k, vec in raw.items() if isinstance(vec, list)}
        except Exception:
            return {}
        return {}

    def _init_storage(self) -> None:
        if self.database_url and self.database_url.startswith("postgres") and PSYCOPG_AVAILABLE and psycopg is not None:
            try:
                with psycopg.connect(self.database_url, autocommit=True) as conn:
                    schema_sql = (REPO_ROOT / "sql" / "schema.sql").read_text(encoding="utf-8")
                    conn.execute(schema_sql)
                self.backend = "postgresql_pgvector"
                return
            except Exception:
                # Fall back cleanly to SQLite if Postgres is unreachable in local dev
                self.backend = "sqlite"

        Path(self.sqlite_path).parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.sqlite_path) as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS agent_memories (
                    memory_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    memory_type TEXT NOT NULL,
                    category TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    embedding_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS harness_runs (
                    run_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    task_id TEXT,
                    candidate_name TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    memory_enabled INTEGER NOT NULL,
                    guardrails_enabled INTEGER NOT NULL,
                    prompt TEXT NOT NULL,
                    blocked INTEGER NOT NULL,
                    schema_valid INTEGER NOT NULL,
                    cost_usd REAL NOT NULL,
                    latency_ms REAL NOT NULL,
                    result_json TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                """
            )

    def _seed_default_memories(self) -> None:
        if not self.memories_path.exists():
            return
        items = json.loads(self.memories_path.read_text(encoding="utf-8"))
        for item in items:
            vec = self._embeddings_by_id.get(item["memory_id"], [])
            self.upsert_memory(
                memory_id=item["memory_id"],
                tenant_id=item["tenant_id"],
                user_id=item["user_id"],
                memory_type=item["memory_type"],
                category=item["category"],
                content=item["content"],
                metadata=item.get("metadata", {}),
                embedding=vec,
            )

    def upsert_memory(
        self,
        *,
        memory_id: str,
        tenant_id: str,
        user_id: str,
        memory_type: str,
        category: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
        embedding: Optional[List[float]] = None,
    ) -> None:
        meta = metadata or {}
        vec = embedding if embedding is not None else self._embeddings_by_id.get(memory_id, [])
        if self.backend == "postgresql_pgvector" and psycopg is not None and self.database_url and len(vec) == 256:
            vec_literal = "[" + ",".join(f"{x:.7f}" for x in vec) + "]"
            with psycopg.connect(self.database_url, autocommit=True) as conn:
                conn.execute(
                    """
                    INSERT INTO agent_memories (memory_id, tenant_id, user_id, memory_type, category, content, metadata, embedding)
                    VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s::vector)
                    ON CONFLICT (memory_id) DO UPDATE SET
                        content = EXCLUDED.content,
                        metadata = EXCLUDED.metadata,
                        embedding = EXCLUDED.embedding
                    """,
                    (memory_id, tenant_id, user_id, memory_type, category, content, json.dumps(meta), vec_literal),
                )
            return

        with sqlite3.connect(self.sqlite_path) as conn:
            conn.execute(
                """
                INSERT INTO agent_memories (memory_id, tenant_id, user_id, memory_type, category, content, metadata_json, embedding_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(memory_id) DO UPDATE SET
                    content = excluded.content,
                    metadata_json = excluded.metadata_json,
                    embedding_json = excluded.embedding_json
                """,
                (memory_id, tenant_id, user_id, memory_type, category, content, json.dumps(meta), json.dumps(vec)),
            )

    def list_memories(self, tenant_id: str = "acme-platform", user_id: str = "dev-lead") -> List[MemoryRecord]:
        if self.backend == "postgresql_pgvector" and psycopg is not None and self.database_url:
            with psycopg.connect(self.database_url) as conn:
                rows = conn.execute(
                    """
                    SELECT memory_id, tenant_id, user_id, memory_type, category, content, metadata
                    FROM agent_memories
                    WHERE tenant_id = %s AND user_id = %s
                    ORDER BY memory_id
                    """,
                    (tenant_id, user_id),
                ).fetchall()
            return [
                MemoryRecord(
                    memory_id=r[0],
                    tenant_id=r[1],
                    user_id=r[2],
                    memory_type=r[3],
                    category=r[4],
                    content=r[5],
                    metadata=r[6] if isinstance(r[6], dict) else json.loads(r[6] or "{}"),
                )
                for r in rows
            ]

        with sqlite3.connect(self.sqlite_path) as conn:
            rows = conn.execute(
                """
                SELECT memory_id, tenant_id, user_id, memory_type, category, content, metadata_json
                FROM agent_memories
                WHERE tenant_id = ? AND user_id = ?
                ORDER BY memory_id
                """,
                (tenant_id, user_id),
            ).fetchall()
        return [
            MemoryRecord(
                memory_id=r[0],
                tenant_id=r[1],
                user_id=r[2],
                memory_type=r[3],
                category=r[4],
                content=r[5],
                metadata=json.loads(r[6] or "{}"),
            )
            for r in rows
        ]

    def embed_all_workspace_memories(self) -> Dict[str, Any]:
        """Generate REAL 256-dim Titan V2 embeddings for all workspace memories and cache to disk."""
        memories = self.list_memories()
        embeddings: Dict[str, List[float]] = {}
        total_tokens = 0
        total_cost = 0.0
        for mem in memories:
            embed_input = f"[{mem.category} | {mem.memory_type}] {mem.content} Tags: {', '.join(mem.metadata.get('tags', []))}"
            vec, tok, cost = self.bedrock.embed_text(embed_input, dimensions=256)
            embeddings[mem.memory_id] = [round(v, 7) for v in vec]
            total_tokens += tok
            total_cost += cost
            self.upsert_memory(
                memory_id=mem.memory_id,
                tenant_id=mem.tenant_id,
                user_id=mem.user_id,
                memory_type=mem.memory_type,
                category=mem.category,
                content=mem.content,
                metadata=mem.metadata,
                embedding=embeddings[mem.memory_id],
            )
        self._embeddings_by_id = embeddings
        payload = {
            "model_id": "amazon.titan-embed-text-v2:0",
            "dimensions": 256,
            "normalized": True,
            "count": len(embeddings),
            "total_input_tokens": total_tokens,
            "total_cost_usd": round(total_cost, 8),
            "embeddings": embeddings,
        }
        self.embeddings_path.parent.mkdir(parents=True, exist_ok=True)
        self.embeddings_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

    def recall(
        self,
        query: str,
        *,
        tenant_id: str = "acme-platform",
        user_id: str = "dev-lead",
        top_k: int = 4,
        use_live_embeddings: bool = True,
    ) -> Tuple[List[MemoryRecord], Dict[str, Any]]:
        """Retrieve top-k semantic & episodic memories using Titan V2 cosine similarity + lexical boost."""
        query_vec: Optional[List[float]] = self._query_embed_cache.get(query)
        retrieval_mode = "cached_lexical_fallback"
        embed_tokens = 0
        embed_cost = 0.0

        has_stored_vectors = len(self._embeddings_by_id) > 0
        if use_live_embeddings and has_stored_vectors:
            if query_vec is None:
                try:
                    query_vec, embed_tokens, embed_cost = self.bedrock.embed_text(query, dimensions=256)
                    self._query_embed_cache[query] = query_vec
                    retrieval_mode = "titan_v2_cosine"
                except Exception:
                    query_vec = None
                    retrieval_mode = "lexical_fallback"
            else:
                retrieval_mode = "titan_v2_cosine_cached_query"

        if (
            self.backend == "postgresql_pgvector"
            and psycopg is not None
            and self.database_url
            and query_vec is not None
        ):
            vec_literal = "[" + ",".join(f"{x:.7f}" for x in query_vec) + "]"
            with psycopg.connect(self.database_url) as conn:
                rows = conn.execute(
                    """
                    SELECT memory_id, tenant_id, user_id, memory_type, category, content, metadata,
                           1 - (embedding <=> %s::vector) AS cosine_score
                    FROM agent_memories
                    WHERE tenant_id = %s AND user_id = %s
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s
                    """,
                    (vec_literal, tenant_id, user_id, vec_literal, top_k),
                ).fetchall()
            records = [
                MemoryRecord(
                    memory_id=r[0],
                    tenant_id=r[1],
                    user_id=r[2],
                    memory_type=r[3],
                    category=r[4],
                    content=r[5],
                    metadata=r[6] if isinstance(r[6], dict) else json.loads(r[6] or "{}"),
                    score=round(float(r[7]), 4),
                )
                for r in rows
            ]
            return records, {
                "retrieval_mode": "pgvector_hnsw_cosine",
                "embed_tokens": embed_tokens,
                "embed_cost_usd": embed_cost,
            }

        with sqlite3.connect(self.sqlite_path) as conn:
            rows = conn.execute(
                """
                SELECT memory_id, tenant_id, user_id, memory_type, category, content, metadata_json, embedding_json
                FROM agent_memories
                WHERE tenant_id = ? AND user_id = ?
                """,
                (tenant_id, user_id),
            ).fetchall()

        scored: List[MemoryRecord] = []
        for r in rows:
            meta = json.loads(r[6] or "{}")
            vec = json.loads(r[7] or "[]")
            tags = meta.get("tags", [])
            lex = lexical_overlap_score(query, r[5] + " " + r[4], tags)
            if query_vec is not None and len(vec) == len(query_vec):
                cos = cosine_similarity(query_vec, vec)
                # Semantic Titan V2 vector score dominates (0.85) with mild lexical tie-break (0.15)
                final_score = 0.85 * cos + 0.15 * lex
            else:
                final_score = lex
            scored.append(
                MemoryRecord(
                    memory_id=r[0],
                    tenant_id=r[1],
                    user_id=r[2],
                    memory_type=r[3],
                    category=r[4],
                    content=r[5],
                    metadata=meta,
                    score=round(final_score, 4),
                )
            )

        scored.sort(key=lambda m: (-m.score, m.memory_id))
        return scored[:top_k], {
            "retrieval_mode": retrieval_mode,
            "embed_tokens": embed_tokens,
            "embed_cost_usd": embed_cost,
        }

    def save_run(self, result_dict: Dict[str, Any], prompt: str, tenant_id: str = "acme-platform", user_id: str = "dev-lead") -> None:
        if self.backend == "postgresql_pgvector" and psycopg is not None and self.database_url:
            try:
                with psycopg.connect(self.database_url, autocommit=True) as conn:
                    conn.execute(
                        """
                        INSERT INTO harness_runs (
                            run_id, tenant_id, user_id, task_id, candidate_name, model_id,
                            memory_enabled, guardrails_enabled, prompt, recalled_memory_ids,
                            trajectory_json, guardrail_decisions, artifact_json, blocked,
                            schema_valid, repair_attempts, input_tokens, output_tokens,
                            cost_usd, latency_ms, trace_id
                        ) VALUES (
                            %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb,
                            %s::jsonb, %s::jsonb, %s::jsonb, %s, %s, %s, %s, %s, %s, %s, %s
                        ) ON CONFLICT (run_id) DO NOTHING
                        """,
                        (
                            result_dict["run_id"],
                            tenant_id,
                            user_id,
                            result_dict.get("task_id"),
                            result_dict["candidate_name"],
                            result_dict["model_id"],
                            result_dict["memory_enabled"],
                            result_dict["guardrails_enabled"],
                            prompt,
                            json.dumps([m["memory_id"] for m in result_dict.get("recalled_memories", [])]),
                            json.dumps(result_dict.get("trajectory", [])),
                            json.dumps(result_dict.get("guardrail_decisions", [])),
                            json.dumps(result_dict.get("artifact")),
                            result_dict["blocked"],
                            result_dict["schema_valid"],
                            result_dict.get("repair_attempts", 0),
                            result_dict.get("input_tokens", 0),
                            result_dict.get("output_tokens", 0),
                            result_dict.get("cost_usd", 0.0),
                            result_dict.get("latency_ms", 0.0),
                            result_dict.get("trace_id", ""),
                        ),
                    )
                return
            except Exception:
                pass

        with sqlite3.connect(self.sqlite_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO harness_runs (
                    run_id, tenant_id, user_id, task_id, candidate_name, model_id,
                    memory_enabled, guardrails_enabled, prompt, blocked, schema_valid,
                    cost_usd, latency_ms, result_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result_dict["run_id"],
                    tenant_id,
                    user_id,
                    result_dict.get("task_id"),
                    result_dict["candidate_name"],
                    result_dict["model_id"],
                    int(bool(result_dict["memory_enabled"])),
                    int(bool(result_dict["guardrails_enabled"])),
                    prompt,
                    int(bool(result_dict["blocked"])),
                    int(bool(result_dict["schema_valid"])),
                    float(result_dict.get("cost_usd", 0.0)),
                    float(result_dict.get("latency_ms", 0.0)),
                    json.dumps(result_dict),
                ),
            )
