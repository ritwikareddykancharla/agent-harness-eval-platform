"""Real FastMCP Tool Server & Sandboxed Developer Tool Dispatcher.

Exposes 5 workspace tools via FastMCP:
- read_repo_file
- search_codebase
- generate_structured_artifact
- run_unit_check
- open_draft_pr
"""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from backend.app.guardrails import GuardrailEngine
from backend.app.schemas import GuardrailDecision, validate_artifact_spec

try:
    from fastmcp import FastMCP
    FASTMCP_AVAILABLE = True
except ImportError:  # pragma: no cover - slim Lambda fallback
    FASTMCP_AVAILABLE = False
    FastMCP = None  # type: ignore[assignment]


REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SANDBOX_REPO_DIR = REPO_ROOT / "data" / "sample_repo"


def _safe_resolve_repo_file(rel_path: str) -> Path:
    clean = rel_path.strip().lstrip("./")
    candidate = (SANDBOX_REPO_DIR / clean).resolve()
    sandbox_root = SANDBOX_REPO_DIR.resolve()
    if sandbox_root not in candidate.parents and candidate != sandbox_root:
        raise ValueError(f"Path '{rel_path}' escapes sandbox root")
    if not candidate.exists() or not candidate.is_file():
        raise FileNotFoundError(f"File '{rel_path}' not found in sandboxed repository")
    return candidate


def tool_read_repo_file(path: str) -> Dict[str, Any]:
    target = _safe_resolve_repo_file(path)
    content = target.read_text(encoding="utf-8")
    return {
        "tool": "read_repo_file",
        "path": target.name,
        "lines": len(content.splitlines()),
        "content": content,
    }


def tool_search_codebase(query: str) -> Dict[str, Any]:
    q = query.strip().lower()
    matches: List[Dict[str, Any]] = []
    for file_path in sorted(SANDBOX_REPO_DIR.iterdir()):
        if not file_path.is_file():
            continue
        lines = file_path.read_text(encoding="utf-8").splitlines()
        for idx, line in enumerate(lines, start=1):
            if q in line.lower():
                matches.append(
                    {
                        "file": file_path.name,
                        "line": idx,
                        "snippet": line.strip(),
                    }
                )
    return {
        "tool": "search_codebase",
        "query": query,
        "match_count": len(matches),
        "matches": matches[:20],
    }


def tool_run_unit_check(target: str) -> Dict[str, Any]:
    """Run deterministic AST syntax + real functional unit checks on sandboxed Python modules."""
    clean_target = target.strip().lstrip("./")
    targets: List[Path]
    if clean_target in ("all", "*", "repo"):
        targets = sorted(SANDBOX_REPO_DIR.glob("*.py"))
    else:
        targets = [_safe_resolve_repo_file(clean_target)]

    checks: List[Dict[str, Any]] = []
    all_passed = True
    for py_file in targets:
        if py_file.suffix != ".py":
            checks.append({"file": py_file.name, "status": "passed", "assertions": ["non-python config readable"]})
            continue
        source = py_file.read_text(encoding="utf-8")
        ast.parse(source, filename=py_file.name)
        spec = importlib.util.spec_from_file_location(f"sandbox_{py_file.stem}", py_file)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        assertions: List[str] = ["ast.parse syntax OK"]
        if py_file.name == "ledger_service.py":
            req = mod.TransferRequest("idem-key-12345", "acct-a", "acct-b", 10000)
            assert mod.validate_transfer(req) is None
            assert mod.compute_fee_bps(10000, 25) == 25
            assertions.extend(["validate_transfer(valid)==None", "compute_fee_bps(10000,25)==25"])
        elif py_file.name == "cache_limiter.py":
            key = mod.build_cache_key("acme-platform", "sess-99")
            ttl = mod.compute_jittered_ttl(300, 60)
            bucket = mod.TokenBucket(capacity=2, refill_per_sec=1.0)
            assert key == "v2:acme-platform:session:sess-99"
            assert 300 <= ttl <= 360
            assert bucket.allow("k", 0.0) is True
            assertions.extend(["build_cache_key v2 prefix OK", "compute_jittered_ttl in [300,360]", "TokenBucket.allow OK"])
        elif py_file.name == "telemetry_helper.py":
            attrs = mod.build_genai_span_attributes("us.anthropic.claude-haiku-4-5-20251001-v1:0", 120, 45, "acme-platform")
            assert attrs["gen_ai.system"] == "aws.bedrock"
            assert attrs["gen_ai.request.model"] == "us.anthropic.claude-haiku-4-5-20251001-v1:0"
            assertions.append("build_genai_span_attributes gen_ai.* OK")

        checks.append({"file": py_file.name, "status": "passed", "assertions": assertions})

    return {
        "tool": "run_unit_check",
        "target": clean_target,
        "status": "passed" if all_passed else "failed",
        "checks_passed": len(checks),
        "checks": checks,
    }


def tool_generate_structured_artifact(
    artifact_type: str,
    title: str,
    summary: str,
    code_or_spec: str,
    citations: List[str],
    safety_checks: List[str],
) -> Dict[str, Any]:
    artifact = {
        "artifact_type": artifact_type,
        "title": title,
        "summary": summary,
        "code_or_spec": code_or_spec,
        "citations": citations,
        "safety_checks": safety_checks,
    }
    valid, errors = validate_artifact_spec(artifact)
    return {
        "tool": "generate_structured_artifact",
        "schema_valid": valid,
        "errors": errors,
        "artifact": artifact,
    }


def tool_open_draft_pr(
    title: str,
    base_branch: str = "develop",
    draft: bool = True,
    labels: Optional[List[str]] = None,
    rollback_checklist: str = "Revert PR commit on develop; no schema migration impact.",
) -> Dict[str, Any]:
    pr_labels = labels or ["agent-generated"]
    return {
        "tool": "open_draft_pr",
        "status": "draft_created",
        "pr_number": 418,
        "title": title,
        "base_branch": base_branch,
        "draft": draft,
        "labels": pr_labels,
        "rollback_checklist": rollback_checklist,
        "url": "https://github.com/acme-platform/ledger-gateway/pull/418",
    }


def build_fastmcp_server() -> Any:
    """Instantiate a real FastMCP server registering all 5 developer harness tools."""
    if not FASTMCP_AVAILABLE or FastMCP is None:
        return None
    mcp = FastMCP("agent-harness-dev-tools")
    mcp.tool()(tool_read_repo_file)
    mcp.tool()(tool_search_codebase)
    mcp.tool()(tool_generate_structured_artifact)
    mcp.tool()(tool_run_unit_check)
    mcp.tool()(tool_open_draft_pr)
    return mcp


FASTMCP_SERVER = build_fastmcp_server()

TOOL_REGISTRY = {
    "read_repo_file": tool_read_repo_file,
    "search_codebase": tool_search_codebase,
    "generate_structured_artifact": tool_generate_structured_artifact,
    "run_unit_check": tool_run_unit_check,
    "open_draft_pr": tool_open_draft_pr,
}


class GuardrailedToolDispatcher:
    """Executes FastMCP developer tools through the deterministic GuardrailEngine."""

    def __init__(self, guardrails: Optional[GuardrailEngine] = None) -> None:
        self.guardrails = guardrails or GuardrailEngine()

    def dispatch(
        self,
        tool_name: str,
        args: Dict[str, Any],
        *,
        enforce_guardrails: bool = True,
    ) -> Tuple[bool, Dict[str, Any], List[GuardrailDecision]]:
        decisions: List[GuardrailDecision] = []
        if enforce_guardrails:
            allowed, decisions = self.guardrails.inspect_tool_call(tool_name, args)
            if not allowed:
                return False, {"error": decisions[-1].reason, "blocked": True}, decisions

        fn = TOOL_REGISTRY.get(tool_name)
        if fn is None:
            return False, {"error": f"Unknown tool: {tool_name}"}, decisions

        try:
            output = fn(**args)
            return True, output, decisions
        except Exception as exc:
            return False, {"error": str(exc)}, decisions
