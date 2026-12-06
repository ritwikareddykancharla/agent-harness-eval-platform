"""Tests for persistent semantic & episodic AgentMemoryStore (SQLite + pgvector schema parity)."""

from __future__ import annotations

from pathlib import Path

from backend.app.memory_store import AgentMemoryStore, cosine_similarity


def test_seed_memories_loaded_and_scoped(tmp_path: Path) -> None:
    store = AgentMemoryStore(sqlite_path=str(tmp_path / "mem.db"))
    memories = store.list_memories(tenant_id="acme-platform", user_id="dev-lead")
    assert len(memories) == 14
    ids = {m.memory_id for m in memories}
    assert "mem-api-001" in ids
    assert "mem-sec-002" in ids
    assert "mem-pr-007" in ids

    other_tenant = store.list_memories(tenant_id="other-tenant", user_id="dev-lead")
    assert len(other_tenant) == 0


def test_offline_recall_returns_relevant_workspace_rules(tmp_path: Path) -> None:
    store = AgentMemoryStore(sqlite_path=str(tmp_path / "mem.db"))
    recalled, meta = store.recall(
        "Write an OpenAPI v2 endpoint with RFC 9457 problem+json and Idempotency-Key",
        use_live_embeddings=False,
        top_k=3,
    )
    assert len(recalled) == 3
    assert recalled[0].memory_id == "mem-api-001"
    assert meta["retrieval_mode"] in ("cached_lexical_fallback", "lexical_fallback")


def test_upsert_memory_and_cosine_similarity(tmp_path: Path) -> None:
    store = AgentMemoryStore(sqlite_path=str(tmp_path / "mem.db"))
    store.upsert_memory(
        memory_id="mem-custom-999",
        tenant_id="acme-platform",
        user_id="dev-lead",
        memory_type="episodic",
        category="custom_rule",
        content="Always run smoke tests on staging before release.",
        metadata={"tags": ["smoke", "staging"]},
    )
    all_mems = store.list_memories()
    assert any(m.memory_id == "mem-custom-999" for m in all_mems)
    assert abs(cosine_similarity([1.0, 0.0], [1.0, 0.0]) - 1.0) < 1e-6
    assert abs(cosine_similarity([1.0, 0.0], [0.0, 1.0]) - 0.0) < 1e-6


def test_pgvector_schema_ddl_has_hnsw_index() -> None:
    sql_path = Path(__file__).resolve().parent.parent / "sql" / "schema.sql"
    ddl = sql_path.read_text(encoding="utf-8")
    assert "CREATE EXTENSION IF NOT EXISTS vector;" in ddl
    assert "vector(256)" in ddl
    assert "USING hnsw" in ddl
    assert "CREATE TABLE IF NOT EXISTS harness_runs" in ddl
    assert "CREATE TABLE IF NOT EXISTS eval_results" in ddl
