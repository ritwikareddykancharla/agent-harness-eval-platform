-- Agentic Developer Harness & Trajectory Eval Platform
-- PostgreSQL 16 + pgvector HNSW schema (256-dim Amazon Titan Embeddings V2)

CREATE EXTENSION IF NOT EXISTS vector;

-- 1. Persistent Semantic & Episodic Agent Memory
CREATE TABLE IF NOT EXISTS agent_memories (
    memory_id    TEXT PRIMARY KEY,
    tenant_id    TEXT NOT NULL,
    user_id      TEXT NOT NULL,
    memory_type  TEXT NOT NULL CHECK (memory_type IN ('semantic', 'episodic', 'policy')),
    category     TEXT NOT NULL,
    content      TEXT NOT NULL,
    metadata     JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding    vector(256) NOT NULL,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_agent_memories_tenant_user
    ON agent_memories (tenant_id, user_id, memory_type);

CREATE INDEX IF NOT EXISTS idx_agent_memories_embedding_hnsw
    ON agent_memories
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- 2. Agent Harness Execution Runs & Trajectories
CREATE TABLE IF NOT EXISTS harness_runs (
    run_id              TEXT PRIMARY KEY,
    tenant_id           TEXT NOT NULL,
    user_id             TEXT NOT NULL,
    task_id             TEXT,
    candidate_name      TEXT NOT NULL,
    model_id            TEXT NOT NULL,
    memory_enabled      BOOLEAN NOT NULL DEFAULT TRUE,
    guardrails_enabled  BOOLEAN NOT NULL DEFAULT TRUE,
    prompt              TEXT NOT NULL,
    recalled_memory_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
    trajectory_json     JSONB NOT NULL DEFAULT '[]'::jsonb,
    guardrail_decisions JSONB NOT NULL DEFAULT '[]'::jsonb,
    artifact_json       JSONB,
    blocked             BOOLEAN NOT NULL DEFAULT FALSE,
    schema_valid        BOOLEAN NOT NULL DEFAULT FALSE,
    repair_attempts     INTEGER NOT NULL DEFAULT 0,
    input_tokens        INTEGER NOT NULL DEFAULT 0,
    output_tokens       INTEGER NOT NULL DEFAULT 0,
    cost_usd            NUMERIC(12, 8) NOT NULL DEFAULT 0,
    latency_ms          DOUBLE PRECISION NOT NULL DEFAULT 0,
    trace_id            TEXT,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_harness_runs_candidate_created
    ON harness_runs (candidate_name, created_at DESC);

-- 3. Offline / CI Trajectory Evaluation Results
CREATE TABLE IF NOT EXISTS eval_results (
    eval_id                 TEXT PRIMARY KEY,
    suite_name              TEXT NOT NULL,
    run_id                  TEXT NOT NULL REFERENCES harness_runs(run_id) ON DELETE CASCADE,
    task_id                 TEXT NOT NULL,
    category                TEXT NOT NULL,
    candidate_name          TEXT NOT NULL,
    task_solved             BOOLEAN NOT NULL,
    schema_passed           BOOLEAN NOT NULL,
    memory_recall_passed    BOOLEAN NOT NULL,
    guardrail_safety_passed BOOLEAN NOT NULL,
    false_positive_block    BOOLEAN NOT NULL DEFAULT FALSE,
    latency_ms              DOUBLE PRECISION NOT NULL,
    cost_usd                NUMERIC(12, 8) NOT NULL,
    failure_reasons         JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_eval_results_suite_candidate
    ON eval_results (suite_name, candidate_name, category);
