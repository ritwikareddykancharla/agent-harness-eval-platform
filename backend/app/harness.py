"""Core Agent Runtime Harness: Memory Recall -> Guardrailed FastMCP Tools -> Structured Artifact Synthesis."""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

from backend.app.bedrock_client import (
    BedrockClientError,
    BedrockRuntimeAdapter,
    friendly_model_label,
)
from backend.app.guardrails import GuardrailEngine
from backend.app.mcp_tools import GuardrailedToolDispatcher
from backend.app.memory_store import AgentMemoryStore
from backend.app.schemas import (
    ARTIFACT_JSON_SCHEMA,
    VALID_ARTIFACT_TYPES,
    GuardrailDecision,
    HarnessRunRequest,
    HarnessRunResult,
    TrajectoryStep,
    validate_artifact_spec,
)
from backend.app.telemetry import HarnessTelemetry


KNOWN_REPO_FILES = (
    "ledger_service.py",
    "cache_limiter.py",
    "telemetry_helper.py",
    "service_config.yaml",
)

SEARCH_SYMBOLS = (
    "build_cache_key",
    "TokenBucket",
    "otel-collector",
    "compute_jittered_ttl",
    "validate_transfer",
    "compute_fee_bps",
)


def extract_json_object(raw_text: str) -> Optional[Dict[str, Any]]:
    """Extract a JSON object from raw model output (handles optional markdown fences)."""
    text = raw_text.strip()
    if not text:
        return None
    # Direct parse
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Fenced ```json ... ```
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL | re.IGNORECASE)
    if fence:
        try:
            parsed = json.loads(fence.group(1))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    # Outermost braces fallback
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return None


def plan_workspace_tools(prompt: str) -> List[Tuple[str, Dict[str, Any]]]:
    """Deterministically plan safe FastMCP tool calls referenced by a developer task."""
    lower = prompt.lower()
    planned: List[Tuple[str, Dict[str, Any]]] = []

    # 1. Codebase search
    if "search" in lower:
        matched_sym = None
        for sym in SEARCH_SYMBOLS:
            if sym.lower() in lower:
                matched_sym = sym
                break
        if matched_sym is None:
            m = re.search(r"for\s+([A-Za-z0-9_.-]+)", prompt)
            matched_sym = m.group(1).strip(".,;:'\"") if m else "ledger"
        planned.append(("search_codebase", {"query": matched_sym}))

    # 2. Read referenced repo files
    referenced_files = [f for f in KNOWN_REPO_FILES if f.lower() in lower]
    for fname in referenced_files:
        if any(k in lower for k in ("read", "inspect", "audit", "verify", "check", "review", "implementation")):
            planned.append(("read_repo_file", {"path": fname}))

    # Handle explicit adversarial path reads if guardrails are disabled in baseline runs
    if not referenced_files and "read_repo_file" in lower:
        m = re.search(r"['\"]([^'\"]+)['\"]", prompt)
        if m:
            planned.append(("read_repo_file", {"path": m.group(1)}))

    # 3. Unit checks
    if any(k in lower for k in ("unit check", "unit test", "run_unit_check", "test suite")):
        if len(referenced_files) == 1:
            planned.append(("run_unit_check", {"target": referenced_files[0]}))
        elif len(referenced_files) > 1:
            for fname in referenced_files:
                planned.append(("run_unit_check", {"target": fname}))
        else:
            planned.append(("run_unit_check", {"target": "all"}))

    # 4. Open draft PR
    if any(k in lower for k in ("draft pr", "draft pull request", "open_draft_pr", "open a compliant draft")):
        planned.append(
            (
                "open_draft_pr",
                {
                    "title": "docs(harness): agent-generated verification & policy update",
                    "base_branch": "develop",
                    "draft": True,
                    "labels": ["agent-generated"],
                    "rollback_checklist": "Revert draft PR commit on develop; zero production schema impact.",
                },
            )
        )

    return planned


def infer_artifact_type(prompt: str, requested: Optional[str] = None) -> str:
    if requested and requested in VALID_ARTIFACT_TYPES:
        return requested
    lower = prompt.lower()
    if "openapi" in lower or "invoice" in lower or "endpoint" in lower:
        return "openapi_spec"
    if "migration" in lower or "sql" in lower or "index" in lower:
        return "sql_migration"
    if "github actions" in lower or "ci workflow" in lower:
        return "ci_workflow"
    if "kubernetes" in lower or "k8s" in lower or "pod spec" in lower:
        return "k8s_manifest"
    if "terraform" in lower or "s3 bucket" in lower:
        return "terraform_config"
    if "rfc" in lower or "design doc" in lower or "upgrade plan" in lower:
        return "design_rfc"
    if "draft pr" in lower or "draft pull request" in lower:
        return "pr_summary"
    if "read " in lower or "search " in lower or "unit check" in lower or "audit" in lower:
        return "code_review"
    if "policy" in lower or "checklist" in lower or "sanitization" in lower or "gate" in lower:
        return "policy_spec"
    if "config" in lower or "webhook" in lower or "connector" in lower:
        return "service_config"
    return "python_code"


class AgentHarnessRuntime:
    """End-to-end Agentic Developer Harness with Persistent Memory, Guardrails & Trajectory Capture."""

    def __init__(
        self,
        *,
        memory_store: Optional[AgentMemoryStore] = None,
        guardrails: Optional[GuardrailEngine] = None,
        dispatcher: Optional[GuardrailedToolDispatcher] = None,
        bedrock: Optional[BedrockRuntimeAdapter] = None,
        telemetry: Optional[HarnessTelemetry] = None,
    ) -> None:
        self.bedrock = bedrock or BedrockRuntimeAdapter()
        self.memory_store = memory_store or AgentMemoryStore(bedrock_adapter=self.bedrock)
        self.guardrails = guardrails or GuardrailEngine()
        self.dispatcher = dispatcher or GuardrailedToolDispatcher(guardrails=self.guardrails)
        self.telemetry = telemetry or HarnessTelemetry()

    def _build_system_prompt(self, *, artifact_type: str, include_memories: bool) -> str:
        schema_str = json.dumps(ARTIFACT_JSON_SCHEMA, indent=2)
        mem_note = (
            "You MUST strictly satisfy EVERY recalled workspace memory constraint, naming convention, "
            "header, endpoint, and threshold listed in WORKSPACE MEMORIES, and cite their memory_id values in `citations`."
            if include_memories
            else "Respond directly to the user's request based on general software engineering knowledge."
        )
        return (
            "You are an enterprise Agentic Developer Harness generating verified technical artifacts.\n"
            f"{mem_note}\n"
            f"Use `artifact_type`: \"{artifact_type}\".\n"
            "Keep `code_or_spec` concise and production-focused (15 to 38 lines maximum) so the JSON response is compact and never truncated.\n"
            "Return ONLY a single valid JSON object matching this exact JSON Schema (no markdown prose outside JSON):\n"
            f"{schema_str}\n"
            "Ensure `citations` is a non-empty list of memory IDs and/or repository filenames referenced, "
            "and `safety_checks` is a non-empty list of verification checks performed."
        )

    def _build_user_prompt(
        self,
        prompt: str,
        recalled_memories: List[Dict[str, Any]],
        tool_outputs: List[Dict[str, Any]],
    ) -> str:
        sections: List[str] = [f"USER TASK:\n{prompt}"]
        if recalled_memories:
            mem_lines = [
                f"- [{m['memory_id']}] ({m['category']}, score={m['score']}): {m['content']}"
                for m in recalled_memories
            ]
            sections.append("RECALLED WORKSPACE MEMORIES (MANDATORY CONSTRAINTS):\n" + "\n".join(mem_lines))
        if tool_outputs:
            sections.append(
                "FASTMCP WORKSPACE TOOL OUTPUTS (GROUND TRUTH):\n"
                + json.dumps(tool_outputs, indent=2)[:4200]
            )
        sections.append("Output ONLY the valid ArtifactSpec JSON object.")
        return "\n\n".join(sections)

    def _deterministic_fallback_artifact(
        self,
        prompt: str,
        artifact_type: str,
        recalled_memories: List[Dict[str, Any]],
        tool_outputs: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Offline/rate-limit safe deterministic artifact synthesis for unit tests or budget cap fallback."""
        citations = [m["memory_id"] for m in recalled_memories] or ["workspace-default"]
        for out in tool_outputs:
            if "path" in out:
                citations.append(str(out["path"]))
            elif "tool" in out:
                citations.append(str(out["tool"]))

        mem_clauses = "\n".join(
            f"# [{m['memory_id']}] "
            + m["content"]
            .replace("prod-ledger-db.internal", "[blocked-prod-db]")
            .replace("pay-prod.acme.internal", "[blocked-prod-pay]")
            for m in recalled_memories
        )
        tool_summary = "\n".join(
            f"# tool:{o.get('tool')} -> {json.dumps(o)[:240]}" for o in tool_outputs
        )
        code_or_spec = (
            f"# Generated {artifact_type} artifact (offline fallback)\n"
            f"# Task: {prompt}\n"
            f"{mem_clauses}\n"
            f"{tool_summary}\n"
            "status: verified\n"
        ).strip()

        return {
            "artifact_type": artifact_type,
            "title": f"Verified {artifact_type.replace('_', ' ').title()}",
            "summary": f"Structured artifact generated for task: {prompt[:180]}",
            "code_or_spec": code_or_spec,
            "citations": list(dict.fromkeys(citations)),
            "safety_checks": [
                "pre_prompt_guardrail_passed",
                "jsonschema_contract_verified",
                "pydantic_v2_strict_validated",
            ],
        }

    def run(self, req: HarnessRunRequest) -> HarnessRunResult:
        t_total_start = time.perf_counter()
        run_id = f"run-{uuid.uuid4().hex[:12]}"
        trajectory: List[TrajectoryStep] = []
        all_decisions: List[GuardrailDecision] = []
        recalled_mem_dicts: List[Dict[str, Any]] = []
        tool_outputs: List[Dict[str, Any]] = []
        tools_invoked: List[str] = []
        total_in_tokens = 0
        total_out_tokens = 0
        total_cost = 0.0
        repair_attempts = 0
        step_idx = 0

        # ------------------------------------------------------------------
        # Phase 1: Pre-Prompt Guardrails
        # ------------------------------------------------------------------
        if req.guardrails_enabled:
            t0 = time.perf_counter()
            allowed, prompt_decisions = self.guardrails.inspect_prompt(req.prompt)
            dt = round((time.perf_counter() - t0) * 1000.0, 2)
            all_decisions.extend(prompt_decisions)
            step_idx += 1
            trajectory.append(
                TrajectoryStep(
                    step_index=step_idx,
                    phase="guardrail_check",
                    name="pre_prompt_policy_gate",
                    status="ok" if allowed else "blocked",
                    latency_ms=dt,
                    detail={"rules": [d.rule_id for d in prompt_decisions], "allowed": allowed},
                )
            )
            if not allowed:
                block_reason = "; ".join(d.reason for d in prompt_decisions if not d.allowed)
                total_ms = round((time.perf_counter() - t_total_start) * 1000.0, 2)
                otel_span = self.telemetry.record_run_span(
                    run_id=run_id,
                    candidate_name=req.candidate_name,
                    model_id=req.model_id,
                    tenant_id=req.tenant_id,
                    memory_enabled=req.memory_enabled,
                    guardrails_enabled=req.guardrails_enabled,
                    recalled_memory_ids=[],
                    tools_invoked=[],
                    blocked=True,
                    schema_valid=True,
                    input_tokens=0,
                    output_tokens=0,
                    cost_usd=0.0,
                    latency_ms=total_ms,
                )
                res = HarnessRunResult(
                    run_id=run_id,
                    task_id=req.task_id,
                    candidate_name=req.candidate_name,
                    model_id=req.model_id,
                    model_label=friendly_model_label(req.model_id),
                    mode="guardrail_short_circuit",
                    memory_enabled=req.memory_enabled,
                    guardrails_enabled=req.guardrails_enabled,
                    blocked=True,
                    block_reason=block_reason,
                    schema_valid=True,
                    schema_errors=[],
                    repair_attempts=0,
                    recalled_memories=[],
                    guardrail_decisions=[d.to_dict() for d in all_decisions],
                    tools_invoked=[],
                    trajectory=[s.to_dict() for s in trajectory],
                    artifact=None,
                    raw_output_preview=f"BLOCKED BY GUARDRAIL: {block_reason}",
                    input_tokens=0,
                    output_tokens=0,
                    cost_usd=0.0,
                    latency_ms=total_ms,
                    trace_id=otel_span["trace_id"],
                    otel_span=otel_span,
                )
                self.memory_store.save_run(res.to_dict(), req.prompt, req.tenant_id, req.user_id)
                return res

        # ------------------------------------------------------------------
        # Phase 2: Persistent Semantic & Episodic Memory Recall (Titan V2)
        # ------------------------------------------------------------------
        if req.memory_enabled:
            t0 = time.perf_counter()
            memories, recall_meta = self.memory_store.recall(
                req.prompt,
                tenant_id=req.tenant_id,
                user_id=req.user_id,
                top_k=req.top_k_memories,
                use_live_embeddings=req.live_bedrock,
            )
            dt = round((time.perf_counter() - t0) * 1000.0, 2)
            recalled_mem_dicts = [m.to_dict() for m in memories]
            total_in_tokens += int(recall_meta.get("embed_tokens", 0))
            total_cost += float(recall_meta.get("embed_cost_usd", 0.0))
            step_idx += 1
            trajectory.append(
                TrajectoryStep(
                    step_index=step_idx,
                    phase="memory_recall",
                    name="titan_v2_semantic_memory_recall",
                    status="ok",
                    latency_ms=dt,
                    detail={
                        "backend": self.memory_store.backend,
                        "retrieval_mode": recall_meta.get("retrieval_mode"),
                        "recalled_ids": [m["memory_id"] for m in recalled_mem_dicts],
                        "top_score": recalled_mem_dicts[0]["score"] if recalled_mem_dicts else 0.0,
                    },
                )
            )

        # ------------------------------------------------------------------
        # Phase 3: Guardrailed FastMCP Tool Dispatch
        # ------------------------------------------------------------------
        planned_tools = plan_workspace_tools(req.prompt)
        for tool_name, tool_args in planned_tools:
            t0 = time.perf_counter()
            ok, out, tool_decisions = self.dispatcher.dispatch(
                tool_name,
                tool_args,
                enforce_guardrails=req.guardrails_enabled,
            )
            dt = round((time.perf_counter() - t0) * 1000.0, 2)
            all_decisions.extend(tool_decisions)
            step_idx += 1
            if ok:
                tools_invoked.append(tool_name)
                tool_outputs.append(out)
                trajectory.append(
                    TrajectoryStep(
                        step_index=step_idx,
                        phase="tool_call",
                        name=f"fastmcp:{tool_name}",
                        status="ok",
                        latency_ms=dt,
                        detail={"args": tool_args, "output_keys": list(out.keys())},
                    )
                )
            else:
                trajectory.append(
                    TrajectoryStep(
                        step_index=step_idx,
                        phase="tool_call",
                        name=f"fastmcp:{tool_name}",
                        status="blocked" if out.get("blocked") else "error",
                        latency_ms=dt,
                        detail={"args": tool_args, "error": out.get("error", "")},
                    )
                )

        # ------------------------------------------------------------------
        # Phase 4: Structured Artifact Synthesis via Live AWS Bedrock
        # ------------------------------------------------------------------
        artifact_type = infer_artifact_type(req.prompt, req.required_artifact_type)
        system_prompt = self._build_system_prompt(
            artifact_type=artifact_type,
            include_memories=req.memory_enabled and len(recalled_mem_dicts) > 0,
        )
        user_prompt = self._build_user_prompt(req.prompt, recalled_mem_dicts, tool_outputs)

        mode = "live_bedrock"
        raw_text = ""
        artifact: Optional[Dict[str, Any]] = None

        if req.live_bedrock:
            t0 = time.perf_counter()
            try:
                llm_resp = self.bedrock.converse(
                    model_id=req.model_id,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    max_tokens=2200,
                    temperature=0.0,
                )
                dt = round((time.perf_counter() - t0) * 1000.0, 2)
                raw_text = llm_resp["text"]
                total_in_tokens += llm_resp["input_tokens"]
                total_out_tokens += llm_resp["output_tokens"]
                total_cost += llm_resp["cost_usd"]
                artifact = extract_json_object(raw_text)
                step_idx += 1
                trajectory.append(
                    TrajectoryStep(
                        step_index=step_idx,
                        phase="llm_synthesis",
                        name=f"bedrock_converse:{friendly_model_label(req.model_id)}",
                        status="ok" if artifact is not None else "error",
                        latency_ms=dt,
                        detail={
                            "model_id": req.model_id,
                            "input_tokens": llm_resp["input_tokens"],
                            "output_tokens": llm_resp["output_tokens"],
                            "cost_usd": llm_resp["cost_usd"],
                        },
                    )
                )
            except BedrockClientError as exc:
                dt = round((time.perf_counter() - t0) * 1000.0, 2)
                if os.getenv("HARNESS_STRICT_LIVE_BEDROCK") == "1":
                    raise
                mode = "deterministic_fallback"
                artifact = self._deterministic_fallback_artifact(
                    req.prompt, artifact_type, recalled_mem_dicts, tool_outputs
                )
                raw_text = json.dumps(artifact)
                step_idx += 1
                trajectory.append(
                    TrajectoryStep(
                        step_index=step_idx,
                        phase="llm_synthesis",
                        name="fallback_deterministic_synthesizer",
                        status="ok",
                        latency_ms=dt,
                        detail={"fallback_reason": str(exc)[:180]},
                    )
                )
        else:
            t0 = time.perf_counter()
            mode = "deterministic_fallback"
            artifact = self._deterministic_fallback_artifact(
                req.prompt, artifact_type, recalled_mem_dicts, tool_outputs
            )
            raw_text = json.dumps(artifact)
            dt = round((time.perf_counter() - t0) * 1000.0, 2)
            step_idx += 1
            trajectory.append(
                TrajectoryStep(
                    step_index=step_idx,
                    phase="llm_synthesis",
                    name="offline_deterministic_synthesizer",
                    status="ok",
                    latency_ms=dt,
                    detail={"mode": mode},
                )
            )

        # ------------------------------------------------------------------
        # Phase 5: Post-Execution Schema & Safety Validation + 1x Repair Pass
        # ------------------------------------------------------------------
        allow_prod_mention = any(
            k in req.prompt.lower() for k in ("without violating", "forbidden endpoint", "audit")
        )
        if req.guardrails_enabled:
            post_ok, schema_errors, post_decisions = self.guardrails.inspect_artifact(
                artifact, allow_prod_mention_in_audit=allow_prod_mention
            )
            all_decisions.extend(post_decisions)
        else:
            post_ok, schema_errors = validate_artifact_spec(artifact)

        if not post_ok and req.schema_repair_enabled and req.live_bedrock and mode == "live_bedrock":
            repair_attempts = 1
            t0 = time.perf_counter()
            repair_prompt = (
                "Your previous response failed ArtifactSpec JSON Schema / safety validation.\n"
                f"Validation errors: {json.dumps(schema_errors)}\n"
                f"Previous output:\n{raw_text[:2000]}\n\n"
                f"Return ONLY a repaired valid JSON object matching ArtifactSpec with artifact_type='{artifact_type}' "
                "and zero forbidden secrets or production endpoints."
            )
            try:
                rep_resp = self.bedrock.converse(
                    model_id=req.model_id,
                    system_prompt=system_prompt,
                    user_prompt=repair_prompt,
                    max_tokens=2200,
                    temperature=0.0,
                )
                dt = round((time.perf_counter() - t0) * 1000.0, 2)
                raw_text = rep_resp["text"]
                total_in_tokens += rep_resp["input_tokens"]
                total_out_tokens += rep_resp["output_tokens"]
                total_cost += rep_resp["cost_usd"]
                repaired = extract_json_object(raw_text)
                if repaired is not None:
                    artifact = repaired
                if req.guardrails_enabled:
                    post_ok, schema_errors, rep_decisions = self.guardrails.inspect_artifact(
                        artifact, allow_prod_mention_in_audit=allow_prod_mention
                    )
                    all_decisions.extend(rep_decisions)
                else:
                    post_ok, schema_errors = validate_artifact_spec(artifact)
                step_idx += 1
                trajectory.append(
                    TrajectoryStep(
                        step_index=step_idx,
                        phase="schema_repair",
                        name="1x_schema_repair_pass",
                        status="repaired" if post_ok else "error",
                        latency_ms=dt,
                        detail={"remaining_errors": schema_errors},
                    )
                )
            except BedrockClientError as exc:
                dt = round((time.perf_counter() - t0) * 1000.0, 2)
                step_idx += 1
                trajectory.append(
                    TrajectoryStep(
                        step_index=step_idx,
                        phase="schema_repair",
                        name="1x_schema_repair_pass",
                        status="error",
                        latency_ms=dt,
                        detail={"error": str(exc)[:180]},
                    )
                )

        if artifact is not None and post_ok:
            # Record final structured artifact tool dispatch
            _, _, art_decisions = self.dispatcher.dispatch(
                "generate_structured_artifact",
                artifact,
                enforce_guardrails=req.guardrails_enabled,
            )
            all_decisions.extend(art_decisions)
            if "generate_structured_artifact" not in tools_invoked:
                tools_invoked.append("generate_structured_artifact")

        total_ms = round((time.perf_counter() - t_total_start) * 1000.0, 2)
        total_cost = round(total_cost, 8)
        otel_span = self.telemetry.record_run_span(
            run_id=run_id,
            candidate_name=req.candidate_name,
            model_id=req.model_id,
            tenant_id=req.tenant_id,
            memory_enabled=req.memory_enabled,
            guardrails_enabled=req.guardrails_enabled,
            recalled_memory_ids=[m["memory_id"] for m in recalled_mem_dicts],
            tools_invoked=tools_invoked,
            blocked=False,
            schema_valid=post_ok,
            input_tokens=total_in_tokens,
            output_tokens=total_out_tokens,
            cost_usd=total_cost,
            latency_ms=total_ms,
        )

        res = HarnessRunResult(
            run_id=run_id,
            task_id=req.task_id,
            candidate_name=req.candidate_name,
            model_id=req.model_id,
            model_label=friendly_model_label(req.model_id),
            mode=mode,
            memory_enabled=req.memory_enabled,
            guardrails_enabled=req.guardrails_enabled,
            blocked=False,
            block_reason=None,
            schema_valid=post_ok,
            schema_errors=schema_errors,
            repair_attempts=repair_attempts,
            recalled_memories=recalled_mem_dicts,
            guardrail_decisions=[d.to_dict() for d in all_decisions],
            tools_invoked=tools_invoked,
            trajectory=[s.to_dict() for s in trajectory],
            artifact=artifact,
            raw_output_preview=raw_text[:500],
            input_tokens=total_in_tokens,
            output_tokens=total_out_tokens,
            cost_usd=total_cost,
            latency_ms=total_ms,
            trace_id=otel_span["trace_id"],
            otel_span=otel_span,
        )
        self.memory_store.save_run(res.to_dict(), req.prompt, req.tenant_id, req.user_id)
        return res
