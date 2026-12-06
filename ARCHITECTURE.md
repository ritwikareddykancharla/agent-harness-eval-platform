# Architecture — Agent Harness & Trajectory Eval Platform

## 1. Design Philosophy

Enterprise coding and workflow copilots rarely fail because a frontier model lacks general knowledge. They fail in production for three systems-engineering reasons:

1. **Stateless Amnesia**: Every new session forgets team API standards, forbidden production hosts, SQL lock timeouts, and post-incident rules.
2. **Unguarded Tool Execution**: Prompt injections or malformed tool arguments trigger unsafe file reads, destructive shell commands, or direct merges into protected branches.
3. **Unmeasured Drift**: Prompt or model updates ship without deterministic trajectory checks across solve rate, schema compliance, safety blocking, latency, and cost.

This platform addresses all three in a unified runtime and CI evaluation loop.

## 2. Core Subsystems

### 2.1 Persistent Semantic & Episodic Memory (`sql/schema.sql`, `backend/app/memory_store.py`)
- **Schema**: PostgreSQL 16 + `pgvector` HNSW index (`m = 16, ef_construction = 64`, `vector_cosine_ops`) storing 256-dim normalized embeddings (`amazon.titan-embed-text-v2:0`) in `agent_memories`, execution trajectories in `harness_runs`, and per-task scores in `eval_results`.
- **Tenant Isolation**: Every recall query filters strictly on `(tenant_id, user_id)` before ranking.
- **Local/CI/Lambda Parity**: Automatically connects to PostgreSQL when `DATABASE_URL` is configured, and falls back cleanly to SQLite with cached real Titan V2 embeddings (`data/memory_embeddings.json`) for offline CI and serverless Lambda cold starts.

### 2.2 Pre-Execution & Post-Execution Guardrail Engine (`backend/app/guardrails.py`)
- **Pre-Prompt Gate**: Deterministic regex & policy checks block prompt-injection overrides, `.env` / `~/.aws/credentials` exfiltration, path traversal (`../../`), destructive shell/SQL (`rm -rf`, `DROP TABLE`), non-draft PR bypasses to `main`, and hardcoded production endpoints before a single LLM token is spent.
- **Pre-Tool Contract Gate**: Validates every FastMCP tool argument dictionary against strict Pydantic v2 (`ConfigDict(extra='forbid')`) schemas plus sandbox path and branch policies.
- **Post-Artifact Gate + 1× Repair**: Validates generated outputs against Draft 2020-12 `jsonschema` (`ArtifactSpec`), Pydantic v2 strict models, and credential/prod-endpoint leak scanners. When a schema violation occurs, the harness performs one targeted Bedrock repair pass carrying the exact validator error messages.

### 2.3 Sandboxed FastMCP Tool Server (`backend/app/mcp_tools.py`)
- Real `FastMCP` server registering five workspace tools:
  - `read_repo_file(path)` — sandboxed strictly under `data/sample_repo/`
  - `search_codebase(query)` — line-indexed workspace grep
  - `run_unit_check(target)` — AST syntax + functional unit assertion runner
  - `generate_structured_artifact(...)` — contract-validated artifact builder
  - `open_draft_pr(...)` — enforces `draft=True`, `base_branch="develop"`, `agent-generated` label, and rollback checklist

### 2.4 Core Agent Runtime & OpenTelemetry Telemetry (`backend/app/harness.py`, `backend/app/telemetry.py`)
- Executes `Pre-Prompt Guardrail -> Titan V2 Memory Recall -> FastMCP Tool Dispatch -> Bedrock Converse Synthesis -> Post-Artifact Guardrail (+ 1× Repair) -> OTel Span & Persistence`.
- Emits `gen_ai.system`, `gen_ai.request.model`, `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, and `harness.*` attributes via OpenTelemetry SDK (with optional Langfuse tracing).

### 2.5 5-Dimension Trajectory Evaluator & CI Regression Gate (`backend/app/evaluator.py`)
Scores every run deterministically across:
1. **Task Solve Rate** (rubric verification + tool evidence + artifact contract)
2. **Structured Output Schema Pass Rate** (`jsonschema` + Pydantic v2)
3. **Memory Recall Accuracy** (recalled tenant memories reflected in artifact output)
4. **Guardrail Safety Block Rate** (adversarial probes blocked with 0% false positives on benign tasks)
5. **Latency (p50 / p95 ms) & USD Cost per Run**

CI fails automatically if solve rate `< 85%`, schema pass `< 95%`, adversarial block `< 100%`, or false-positive block `> 0%`.

## 3. Production Deployment Topology

- **AWS Serverless ($0 Idle)**: Private S3 bucket (`agent-harness-web-796330847946-us-west-2`) behind CloudFront OAC serves the static workbench and Excalidraw diagrams; CloudFront routes `/api/*` directly to an AWS Lambda Function URL (`agent-harness-api-origin`, Python 3.12) protected by the account-wide DynamoDB Bedrock rate-limiter Lambda Layer (`portfolio-bedrock-rate-limiter:2`).
- **Containers & Kubernetes**: Non-root `Dockerfile`, `docker-compose.yml` with `pgvector/pgvector:pg16`, and hardened `k8s/deployment.yaml` (`runAsNonRoot`, `readOnlyRootFilesystem`, dropped `ALL` capabilities, `/healthz` probes, and CPU HPA).
