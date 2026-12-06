"""FastAPI ASGI server for Agentic Developer Harness, Guardrails, Memory & Trajectory Eval Platform."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from backend.app.bedrock_client import CLAUDE_HAIKU_45_ID, NOVA_LITE_ID, TITAN_EMBED_V2_ID
from backend.app.harness import AgentHarnessRuntime
from backend.app.mcp_tools import FASTMCP_AVAILABLE, TOOL_REGISTRY
from backend.app.schemas import ARTIFACT_JSON_SCHEMA, HarnessRunRequest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
WEB_DIR = REPO_ROOT / "web"
BENCHMARK_RESULTS_PATH = REPO_ROOT / "benchmarks" / "results.json"
EVAL_SUITE_PATH = REPO_ROOT / "data" / "eval_suite_40.jsonl"

app = FastAPI(
    title="Agent Harness & Trajectory Eval Platform",
    version="1.0.0",
    description="Agentic Developer Harness with pgvector Persistent Memory, Policy Guardrails, FastMCP Tool Sandbox & Live Bedrock Trajectory Evals.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_RUNTIME = AgentHarnessRuntime()


class RunHarnessPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(..., min_length=3, max_length=4000)
    tenant_id: str = Field(default="acme-platform", max_length=64)
    user_id: str = Field(default="dev-lead", max_length=64)
    model_id: str = Field(default=CLAUDE_HAIKU_45_ID)
    memory_enabled: bool = Field(default=True)
    guardrails_enabled: bool = Field(default=True)
    schema_repair_enabled: bool = Field(default=True)
    required_artifact_type: Optional[str] = Field(default=None)
    live_bedrock: Optional[bool] = Field(default=None)


@app.get("/healthz")
@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "service": "agent-harness-eval-platform",
        "runtime": "fastapi",
        "version": "1.0.0",
        "aws_region": os.getenv("AWS_REGION", "us-west-2"),
        "memory_backend": _RUNTIME.memory_store.backend,
        "memory_count": len(_RUNTIME.memory_store.list_memories()),
        "fastmcp_available": FASTMCP_AVAILABLE,
        "registered_tools": sorted(TOOL_REGISTRY.keys()),
        "models": {
            "primary_llm": CLAUDE_HAIKU_45_ID,
            "comparison_llm": NOVA_LITE_ID,
            "embeddings": TITAN_EMBED_V2_ID,
        },
        "rate_limit_guard_enabled": os.getenv("PORTFOLIO_RATE_LIMIT_ENABLED", "0") == "1",
    }


@app.get("/api/benchmark")
def get_benchmark() -> Dict[str, Any]:
    if not BENCHMARK_RESULTS_PATH.exists():
        raise HTTPException(status_code=404, detail="Benchmark results not generated yet")
    return json.loads(BENCHMARK_RESULTS_PATH.read_text(encoding="utf-8"))


@app.get("/api/memories")
def list_memories(tenant_id: str = "acme-platform", user_id: str = "dev-lead") -> Dict[str, Any]:
    records = _RUNTIME.memory_store.list_memories(tenant_id=tenant_id, user_id=user_id)
    return {
        "backend": _RUNTIME.memory_store.backend,
        "tenant_id": tenant_id,
        "user_id": user_id,
        "count": len(records),
        "memories": [r.to_dict() for r in records],
    }


@app.get("/api/eval-cases")
def list_eval_cases() -> Dict[str, Any]:
    if not EVAL_SUITE_PATH.exists():
        return {"count": 0, "cases": []}
    cases: List[Dict[str, Any]] = [
        json.loads(line)
        for line in EVAL_SUITE_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return {"count": len(cases), "cases": cases}


@app.get("/api/schema")
def get_artifact_schema() -> Dict[str, Any]:
    return ARTIFACT_JSON_SCHEMA


@app.post("/api/run")
def run_harness(payload: RunHarnessPayload) -> Dict[str, Any]:
    live_flag = (
        payload.live_bedrock
        if payload.live_bedrock is not None
        else os.getenv("HARNESS_LIVE_BEDROCK", "1") == "1"
    )
    allowed_models = {CLAUDE_HAIKU_45_ID, NOVA_LITE_ID}
    model_id = payload.model_id if payload.model_id in allowed_models else CLAUDE_HAIKU_45_ID
    candidate_name = (
        "guardrailed_memory_harness"
        if (payload.memory_enabled and payload.guardrails_enabled)
        else "custom_ablation_run"
    )
    req = HarnessRunRequest(
        prompt=payload.prompt.strip(),
        tenant_id=payload.tenant_id,
        user_id=payload.user_id,
        candidate_name=candidate_name,
        model_id=model_id,
        memory_enabled=payload.memory_enabled,
        guardrails_enabled=payload.guardrails_enabled,
        schema_repair_enabled=payload.schema_repair_enabled,
        required_artifact_type=payload.required_artifact_type,
        live_bedrock=live_flag,
    )
    return _RUNTIME.run(req).to_dict()


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/architecture.svg")
def serve_arch_svg() -> FileResponse:
    return FileResponse(WEB_DIR / "architecture.svg", media_type="image/svg+xml")


@app.get("/sequence_diagram.svg")
def serve_seq_svg() -> FileResponse:
    return FileResponse(WEB_DIR / "sequence_diagram.svg", media_type="image/svg+xml")
