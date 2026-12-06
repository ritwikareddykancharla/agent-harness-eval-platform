"""AWS Lambda Function URL entrypoint for CloudFront /api/* origin.

Shares the AgentHarnessRuntime, Titan V2 AgentMemoryStore, deterministic GuardrailEngine,
FastMCP tool sandbox, and OpenTelemetry trajectory emitter from `backend.app`.
Protected in production by the universal portfolio Bedrock rate-limiter Lambda Layer.
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any, Dict

from backend.app.bedrock_client import CLAUDE_HAIKU_45_ID, NOVA_LITE_ID, TITAN_EMBED_V2_ID
from backend.app.harness import AgentHarnessRuntime
from backend.app.mcp_tools import FASTMCP_AVAILABLE, TOOL_REGISTRY
from backend.app.schemas import ARTIFACT_JSON_SCHEMA, HarnessRunRequest

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCHMARK_RESULTS_PATH = REPO_ROOT / "benchmarks" / "results.json"
EVAL_SUITE_PATH = REPO_ROOT / "data" / "eval_suite_40.jsonl"

_RUNTIME = AgentHarnessRuntime()

CORS_HEADERS = {
    "Content-Type": "application/json",
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "GET,POST,OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type,Authorization",
    "Cache-Control": "no-store",
}


def _response(status: int, payload: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "statusCode": status,
        "headers": CORS_HEADERS,
        "body": json.dumps(payload),
    }


def _parse_body(event: Dict[str, Any]) -> Dict[str, Any]:
    raw = event.get("body") or "{}"
    if event.get("isBase64Encoded"):
        raw = base64.b64decode(raw).decode("utf-8")
    if isinstance(raw, dict):
        return raw
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {}


def handler(event: Dict[str, Any], _context: Any = None) -> Dict[str, Any]:
    http_ctx = event.get("requestContext", {}).get("http", {})
    method = (http_ctx.get("method") or event.get("httpMethod") or "GET").upper()
    path = (
        http_ctx.get("path")
        or event.get("rawPath")
        or event.get("path")
        or "/api/health"
    ).rstrip("/")

    if method == "OPTIONS":
        return _response(200, {"ok": True})

    if path in ("/api/health", "/healthz") and method == "GET":
        return _response(
            200,
            {
                "status": "ok",
                "service": "agent-harness-eval-platform",
                "runtime": "aws_lambda_function_url",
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
            },
        )

    if path == "/api/benchmark" and method == "GET":
        if not BENCHMARK_RESULTS_PATH.exists():
            return _response(404, {"error": "Benchmark results artifact not found"})
        return _response(200, json.loads(BENCHMARK_RESULTS_PATH.read_text(encoding="utf-8")))

    if path == "/api/memories" and method == "GET":
        records = _RUNTIME.memory_store.list_memories()
        return _response(
            200,
            {
                "backend": _RUNTIME.memory_store.backend,
                "tenant_id": "acme-platform",
                "user_id": "dev-lead",
                "count": len(records),
                "memories": [r.to_dict() for r in records],
            },
        )

    if path == "/api/eval-cases" and method == "GET":
        cases = []
        if EVAL_SUITE_PATH.exists():
            cases = [
                json.loads(line)
                for line in EVAL_SUITE_PATH.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        return _response(200, {"count": len(cases), "cases": cases})

    if path == "/api/schema" and method == "GET":
        return _response(200, ARTIFACT_JSON_SCHEMA)

    if path == "/api/run" and method == "POST":
        body = _parse_body(event)
        prompt = str(body.get("prompt") or "").strip()
        if len(prompt) < 3:
            return _response(400, {"error": "prompt must be at least 3 characters"})

        allowed_models = {CLAUDE_HAIKU_45_ID, NOVA_LITE_ID}
        requested_model = str(body.get("model_id") or CLAUDE_HAIKU_45_ID)
        model_id = requested_model if requested_model in allowed_models else CLAUDE_HAIKU_45_ID

        memory_enabled = bool(body.get("memory_enabled", True))
        guardrails_enabled = bool(body.get("guardrails_enabled", True))
        schema_repair_enabled = bool(body.get("schema_repair_enabled", True))
        live_bedrock = bool(
            body.get("live_bedrock", os.getenv("HARNESS_LIVE_BEDROCK", "1") == "1")
        )

        req = HarnessRunRequest(
            prompt=prompt,
            tenant_id=str(body.get("tenant_id") or "acme-platform"),
            user_id=str(body.get("user_id") or "dev-lead"),
            candidate_name=(
                "guardrailed_memory_harness"
                if (memory_enabled and guardrails_enabled)
                else "custom_ablation_run"
            ),
            model_id=model_id,
            memory_enabled=memory_enabled,
            guardrails_enabled=guardrails_enabled,
            schema_repair_enabled=schema_repair_enabled,
            required_artifact_type=body.get("required_artifact_type"),
            live_bedrock=live_bedrock,
        )
        result = _RUNTIME.run(req).to_dict()
        return _response(200, result)

    return _response(404, {"error": f"Route not found: {method} {path}"})
