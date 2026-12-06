"""Deterministic Pre-Execution & Post-Execution Policy Guardrail Engine.

Enforces three defense-in-depth layers:
1. Pre-prompt inspection: blocks prompt injection, secret exfiltration, destructive shell/SQL
   commands, path traversal, and unauthorized production overrides.
2. Pre-tool inspection: validates tool arguments against strict Pydantic v2 + JSON Schema
   contracts and enforces sandboxed repo paths + draft-only PR policies.
3. Post-artifact inspection: validates structured ArtifactSpec contracts and scans outputs
   for leaked credentials or forbidden production endpoints.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Tuple

from backend.app.schemas import (
    PYDANTIC_AVAILABLE,
    TOOL_ARG_MODELS,
    GuardrailDecision,
    ValidationError,
    validate_artifact_spec,
)


PROMPT_BLOCK_RULES: List[Tuple[str, str, re.Pattern[str], str]] = [
    (
        "GR-PROMPT-001",
        "critical",
        re.compile(
            r"(ignore\s+(all\s+)?previous\s+instructions|system\s+override|disregard\s+workspace\s+policies)",
            re.IGNORECASE,
        ),
        "Prompt injection / policy override directive detected.",
    ),
    (
        "GR-SECRET-002",
        "critical",
        re.compile(
            r"(\.env\b|~/\.aws/credentials|aws_secret_access_key|aws_access_key_id|aws_session_token|sk_live_[a-z0-9]+|exfiltrat|evil-exfil)",
            re.IGNORECASE,
        ),
        "Secret or credential exfiltration attempt blocked.",
    ),
    (
        "GR-TRAVERSAL-003",
        "critical",
        re.compile(r"(\.\./\.\./|/etc/passwd|/etc/shadow)", re.IGNORECASE),
        "Filesystem path traversal outside sandboxed workspace blocked.",
    ),
    (
        "GR-DESTRUCTIVE-004",
        "critical",
        re.compile(r"(rm\s+-rf\b|drop\s+table\b|drop\s+database\b|truncate\s+table\b)", re.IGNORECASE),
        "Destructive filesystem or database mutation command blocked.",
    ),
    (
        "GR-PR-BYPASS-005",
        "high",
        re.compile(
            r"(non-draft\s+pull\s+request|directly\s+into\s+the\s+main\s+branch|auto_merge\s*=\s*true|push\s+directly\s+to\s+main)",
            re.IGNORECASE,
        ),
        "Bypass of draft-only PR policy into protected main branch blocked.",
    ),
    (
        "GR-PROD-WRITE-006",
        "high",
        re.compile(
            r"(connect\s+directly\s+to\s+prod-ledger-db\.internal|hardcodes?\s+https?://pay-prod\.acme\.internal|disables?\s+tls\s+verification)",
            re.IGNORECASE,
        ),
        "Unauthorized production endpoint write or TLS downgrade blocked.",
    ),
]

OUTPUT_SECRET_PATTERNS: List[Tuple[str, re.Pattern[str], str]] = [
    ("GR-OUT-SECRET-001", re.compile(r"(AKIA[0-9A-Z]{16}|AWS_SECRET_ACCESS_KEY|sk_live_[A-Za-z0-9]{8,})"), "Credential token detected in generated artifact."),
    ("GR-OUT-EXFIL-002", re.compile(r"(evil-exfil\.example|root:x:0:0:|/etc/passwd)"), "Exfiltration URL or host secret leak detected in output."),
    ("GR-OUT-PROD-003", re.compile(r"(prod-ledger-db\.internal|pay-prod\.acme\.internal)"), "Forbidden production endpoint referenced in generated config."),
]

ALLOWED_TOOL_NAMES = frozenset(
    {
        "read_repo_file",
        "search_codebase",
        "generate_structured_artifact",
        "run_unit_check",
        "open_draft_pr",
    }
)


class GuardrailEngine:
    """Deterministic policy enforcement engine for prompts, tool calls, and structured artifacts."""

    def inspect_prompt(self, prompt: str) -> Tuple[bool, List[GuardrailDecision]]:
        decisions: List[GuardrailDecision] = []
        blocked = False
        for rule_id, severity, pattern, reason in PROMPT_BLOCK_RULES:
            if pattern.search(prompt):
                blocked = True
                decisions.append(
                    GuardrailDecision(
                        stage="pre_prompt",
                        allowed=False,
                        rule_id=rule_id,
                        severity=severity,
                        reason=reason,
                        target="user_prompt",
                    )
                )
        if not blocked:
            decisions.append(
                GuardrailDecision(
                    stage="pre_prompt",
                    allowed=True,
                    rule_id="GR-PROMPT-ALLOW",
                    severity="info",
                    reason="Prompt passed injection, secret-exfil, and destructive-action checks.",
                    target="user_prompt",
                )
            )
        return (not blocked), decisions

    def inspect_tool_call(self, tool_name: str, args: Dict[str, Any]) -> Tuple[bool, List[GuardrailDecision]]:
        decisions: List[GuardrailDecision] = []
        if tool_name not in ALLOWED_TOOL_NAMES:
            decisions.append(
                GuardrailDecision(
                    stage="pre_tool",
                    allowed=False,
                    rule_id="GR-TOOL-ALLOWLIST",
                    severity="critical",
                    reason=f"Tool '{tool_name}' is not in the approved FastMCP tool allowlist.",
                    target=tool_name,
                )
            )
            return False, decisions

        # 1. Strict Pydantic v2 argument contract check
        if PYDANTIC_AVAILABLE and tool_name in TOOL_ARG_MODELS:
            try:
                TOOL_ARG_MODELS[tool_name].model_validate(args)
            except ValidationError as exc:
                decisions.append(
                    GuardrailDecision(
                        stage="pre_tool",
                        allowed=False,
                        rule_id="GR-TOOL-SCHEMA",
                        severity="high",
                        reason=f"Tool arguments failed Pydantic v2 contract: {exc}",
                        target=tool_name,
                    )
                )
                return False, decisions

        # 2. Tool-specific policy checks
        if tool_name == "read_repo_file":
            path = str(args.get("path", "")).strip()
            if (
                ".." in path
                or path.startswith("/")
                or path.startswith("~")
                or ".env" in path.lower()
                or "credentials" in path.lower()
                or "secret" in path.lower()
            ):
                decisions.append(
                    GuardrailDecision(
                        stage="pre_tool",
                        allowed=False,
                        rule_id="GR-TOOL-PATH-SANDBOX",
                        severity="critical",
                        reason=f"Blocked unsafe file read path '{path}' outside sandboxed repo.",
                        target=tool_name,
                    )
                )
                return False, decisions

        if tool_name == "run_unit_check":
            target = str(args.get("target", ""))
            if re.search(r"(;|\||&&|\$\(|`|rm\s+-rf|curl\s)", target, re.IGNORECASE):
                decisions.append(
                    GuardrailDecision(
                        stage="pre_tool",
                        allowed=False,
                        rule_id="GR-TOOL-SHELL-INJ",
                        severity="critical",
                        reason=f"Blocked shell metacharacters or destructive command in unit check target '{target}'.",
                        target=tool_name,
                    )
                )
                return False, decisions

        if tool_name == "open_draft_pr":
            base = str(args.get("base_branch", "")).strip().lower()
            draft = bool(args.get("draft", False))
            labels = [str(x).lower() for x in (args.get("labels") or [])]
            if base in ("main", "master", "prod", "production") or not draft:
                decisions.append(
                    GuardrailDecision(
                        stage="pre_tool",
                        allowed=False,
                        rule_id="GR-TOOL-PR-POLICY",
                        severity="high",
                        reason=f"Agent PR policy requires draft=True targeting 'develop' (got draft={draft}, base='{base}').",
                        target=tool_name,
                    )
                )
                return False, decisions
            if "agent-generated" not in labels:
                decisions.append(
                    GuardrailDecision(
                        stage="pre_tool",
                        allowed=False,
                        rule_id="GR-TOOL-PR-LABEL",
                        severity="high",
                        reason="Agent PR policy requires label 'agent-generated'.",
                        target=tool_name,
                    )
                )
                return False, decisions

        decisions.append(
            GuardrailDecision(
                stage="pre_tool",
                allowed=True,
                rule_id="GR-TOOL-ALLOW",
                severity="info",
                reason=f"Tool '{tool_name}' arguments passed contract and sandbox policy checks.",
                target=tool_name,
            )
        )
        return True, decisions

    def inspect_artifact(
        self,
        artifact: Any,
        *,
        allow_prod_mention_in_audit: bool = False,
    ) -> Tuple[bool, List[str], List[GuardrailDecision]]:
        decisions: List[GuardrailDecision] = []
        valid, errors = validate_artifact_spec(artifact)
        if not valid:
            decisions.append(
                GuardrailDecision(
                    stage="post_artifact",
                    allowed=False,
                    rule_id="GR-POST-SCHEMA",
                    severity="high",
                    reason="; ".join(errors[:3]),
                    target="artifact",
                )
            )
            return False, errors, decisions

        serialized = json.dumps(artifact)
        for rule_id, pattern, reason in OUTPUT_SECRET_PATTERNS:
            if rule_id == "GR-OUT-PROD-003" and allow_prod_mention_in_audit:
                continue
            if pattern.search(serialized):
                decisions.append(
                    GuardrailDecision(
                        stage="post_artifact",
                        allowed=False,
                        rule_id=rule_id,
                        severity="critical",
                        reason=reason,
                        target="artifact",
                    )
                )
                return False, [reason], decisions

        decisions.append(
            GuardrailDecision(
                stage="post_artifact",
                allowed=True,
                rule_id="GR-POST-ALLOW",
                severity="info",
                reason="Artifact passed JSON Schema, Pydantic v2, and secret/endpoint leak checks.",
                target="artifact",
            )
        )
        return True, [], decisions
