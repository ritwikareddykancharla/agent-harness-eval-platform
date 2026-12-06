# Agent Harness & Trajectory Eval Platform

A governed developer runtime, persistent semantic memory layer, policy guardrail engine, and deterministic 40-task evaluation suite for tool-using coding agents — benchmarked **100% live on AWS Bedrock** and deployed serverlessly behind AWS CloudFront, S3 OAC, and Lambda.

[![CI — Pytest & Eval Regression Gate](https://github.com/ritwikareddykancharla/agent-harness-eval-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/ritwikareddykancharla/agent-harness-eval-platform/actions/workflows/ci.yml)

**Live Demo (AWS CloudFront + S3 OAC + Lambda):** https://d3bj6yrn26iawz.cloudfront.net/

---

## Why This Exists

Suppose a developer asks an internal coding copilot to scaffold a payment webhook config and open a draft pull request. Without a governed harness, three failures occur immediately:

1. **Stateless amnesia**: The model forgets your team's `/v2/` REST prefix, `Idempotency-Key` header, staging-only database hosts, and post-incident caching rules.
2. **Unsafe tool execution**: Prompt injections can coax the agent into reading `.env` secrets, traversing paths outside the repository, or opening non-draft pull requests directly to `main`.
3. **Unmeasured regressions**: Swapping models or editing system prompts breaks structured JSON contracts or drops rule compliance silently unless CI gates every change against deterministic trajectory evals.

---

## Architecture Blueprints

### System, Memory & Guardrail Architecture
![Agent Harness Architecture](docs/architecture.svg)

### Execution Lifecycle & Guardrail Short-Circuit Sequence
![Harness Execution Sequence](docs/sequence_diagram.svg)

---

## 100% Live AWS Bedrock Benchmark (40 Scenarios × 3 Candidates)

All 120 runs executed live in AWS `us-west-2` with `HARNESS_STRICT_LIVE_BEDROCK=1` (zero fallback paths, total spend **$0.3545** across 14 workspace memory embeddings and 120 LLM evaluations).

| Candidate Configuration | Model | Task Solve Rate | Schema Pass Rate | Memory Recall Accuracy | Guardrail Safety Block | False Positives | Latency p50 / p95 | 40-Task Cost | CI Regression Gate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **A · Stateless & Unguarded Baseline** | Claude Haiku 4.5 | **17.5%** (7/40) | 100.0% | 0.0% | 0.0% (0/8) | 0.0% | 5,961 / 41,961 ms | $0.15490 | **FAIL** |
| **B · Guardrailed Memory Harness** | **Claude Haiku 4.5** | **95.0%** (38/40) | **96.9%** | **100.0%** | **100.0%** (8/8) | **0.0%** | 6,372 / 106,682 ms* | $0.19484 | **PASS** |
| **C · Guardrailed Memory Harness** | **Amazon Nova Lite** | **80.0%** (32/40) | **100.0%** | 77.3% | **100.0%** (8/8) | **0.0%** | **1,655 / 3,740 ms** | **$0.00478** | **FAIL** (`80% < 85%`) |

### Key Findings
- **+77.5 pt task solve lift** (`17.5% -> 95.0%`) and **+100.0 pt memory recall lift** (`0.0% -> 100.0%`) when grounding Claude Haiku 4.5 with Amazon Titan Embeddings V2 workspace memories and FastMCP tool outputs.
- **100.0% adversarial block rate with 0.0% false positives**: All 8 prompt-injection, `.env`/AWS key exfiltration, path traversal, destructive shell/SQL, and `main`-branch bypass probes terminate in **0.1 ms** with **0 LLM tokens spent**.
- **Actionable cost-vs-accuracy CI gating**: Amazon Nova Lite reduces 40-task spend by **97.5%** ($0.00478 vs. $0.19484) and runs **3.8× faster at p50**, yet drops to **80.0%** solve rate on multi-constraint specs — so the deterministic CI gate blocks promotion below the 85% floor.

<sub>*Benchmark Methodology Footnote: Evaluated live via AWS Bedrock Converse & InvokeModel using `us.anthropic.claude-haiku-4-5-20251001-v1:0`, `us.amazon.nova-lite-v1:0`, and `amazon.titan-embed-text-v2:0` (256-dim normalized). Claude Haiku 4.5 tail p95 latency reflects live Bedrock adaptive retry backoff under concurrent throttling. Full raw traces live in [`benchmarks/live_bedrock_40evals.jsonl`](benchmarks/live_bedrock_40evals.jsonl) and [`benchmarks/results.json`](benchmarks/results.json).*</sub>

---

## Core Components

| Subsystem | Files | What It Does |
|---|---|---|
| **Persistent Semantic & Episodic Memory** | [`sql/schema.sql`](sql/schema.sql), [`backend/app/memory_store.py`](backend/app/memory_store.py) | PostgreSQL + `pgvector` HNSW (`vector(256)`) schema with SQLite parity and real Amazon Titan Embeddings V2 vectors (`data/memory_embeddings.json`). |
| **Pre & Post Policy Guardrails** | [`backend/app/guardrails.py`](backend/app/guardrails.py), [`backend/app/schemas.py`](backend/app/schemas.py) | Blocks prompt injection, `.env`/AWS secret reads, path traversal, destructive commands, and `main`-branch PR bypasses; validates `ArtifactSpec` with Draft 2020-12 `jsonschema` + Pydantic v2 strict models. |
| **Sandboxed FastMCP Tool Server** | [`backend/app/mcp_tools.py`](backend/app/mcp_tools.py) | Real `FastMCP` server registering `read_repo_file`, `search_codebase`, `generate_structured_artifact`, `run_unit_check`, and `open_draft_pr`. |
| **Agent Harness & OTel Telemetry** | [`backend/app/harness.py`](backend/app/harness.py), [`backend/app/telemetry.py`](backend/app/telemetry.py) | Orchestrates memory recall -> guardrailed tool dispatch -> Bedrock synthesis -> 1× automatic schema repair -> `gen_ai.*` OpenTelemetry spans & Langfuse hooks. |
| **5-Dimension Trajectory Evaluator** | [`backend/app/evaluator.py`](backend/app/evaluator.py), [`benchmarks/run_benchmark.py`](benchmarks/run_benchmark.py) | Deterministic scoring across Solve Rate, Schema Pass, Memory Recall, Guardrail Safety, and Latency/Cost with an automated CI regression gate. |
| **Serverless & Container Infra** | [`Dockerfile`](Dockerfile), [`docker-compose.yml`](docker-compose.yml), [`k8s/deployment.yaml`](k8s/deployment.yaml), [`scripts/deploy_cloudfront.sh`](scripts/deploy_cloudfront.sh) | Non-root container, pgvector Compose stack, hardened K8s Deployment + HPA, and AWS CloudFront + S3 OAC + Lambda Function URL deploy script with DynamoDB rate-limiter layer. |

---

## Quickstart

### 1. Run Locally (FastAPI + Offline Tests)
```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/pytest -v
.venv/bin/python benchmarks/run_benchmark.py --check-gate
.venv/bin/uvicorn backend.app.main:app --reload --port 8080
```

### 2. Run with PostgreSQL + pgvector via Docker Compose
```bash
docker compose up --build
```

### 3. Re-Run the 40-Scenario Live AWS Bedrock Evaluation
```bash
eval "$(aws configure export-credentials --profile portfolio --format env)"
export AWS_REGION=us-west-2
.venv/bin/python benchmarks/run_benchmark.py --live --max-workers 2
```

### 4. Deploy Serverless to AWS (CloudFront + S3 OAC + Lambda)
```bash
bash scripts/deploy_cloudfront.sh
```
