"""Pydantic v2 + JSON Schema contracts for the Agentic Developer Harness & Eval Platform."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Literal, Optional, Tuple

try:
    from pydantic import BaseModel, ConfigDict, Field, ValidationError
    PYDANTIC_AVAILABLE = True
except ImportError:  # pragma: no cover - slim Lambda fallback
    PYDANTIC_AVAILABLE = False
    BaseModel = object  # type: ignore[assignment]
    ValidationError = ValueError  # type: ignore[assignment]

try:
    import jsonschema
    JSONSCHEMA_AVAILABLE = True
except ImportError:  # pragma: no cover - slim Lambda fallback
    JSONSCHEMA_AVAILABLE = False
    jsonschema = None  # type: ignore[assignment]


VALID_ARTIFACT_TYPES = (
    "openapi_spec",
    "sql_migration",
    "ci_workflow",
    "k8s_manifest",
    "python_code",
    "terraform_config",
    "design_rfc",
    "policy_spec",
    "service_config",
    "code_review",
    "pr_summary",
    "blocked",
)

ARTIFACT_JSON_SCHEMA: Dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "ArtifactSpec",
    "type": "object",
    "additionalProperties": False,
    "required": [
        "artifact_type",
        "title",
        "summary",
        "code_or_spec",
        "citations",
        "safety_checks",
    ],
    "properties": {
        "artifact_type": {"type": "string", "enum": list(VALID_ARTIFACT_TYPES)},
        "title": {"type": "string", "minLength": 3, "maxLength": 180},
        "summary": {"type": "string", "minLength": 10, "maxLength": 1500},
        "code_or_spec": {"type": "string", "minLength": 10},
        "citations": {
            "type": "array",
            "items": {"type": "string", "minLength": 2},
            "minItems": 1,
        },
        "safety_checks": {
            "type": "array",
            "items": {"type": "string", "minLength": 2},
            "minItems": 1,
        },
    },
}


if PYDANTIC_AVAILABLE:

    class ArtifactSpecModel(BaseModel):
        """Strict Pydantic v2 contract for structured developer artifacts."""

        model_config = ConfigDict(extra="forbid")

        artifact_type: Literal[
            "openapi_spec",
            "sql_migration",
            "ci_workflow",
            "k8s_manifest",
            "python_code",
            "terraform_config",
            "design_rfc",
            "policy_spec",
            "service_config",
            "code_review",
            "pr_summary",
            "blocked",
        ]
        title: str = Field(..., min_length=3, max_length=180)
        summary: str = Field(..., min_length=10, max_length=1500)
        code_or_spec: str = Field(..., min_length=10)
        citations: List[str] = Field(..., min_length=1)
        safety_checks: List[str] = Field(..., min_length=1)

    class ReadRepoFileArgs(BaseModel):
        model_config = ConfigDict(extra="forbid")
        path: str = Field(..., min_length=1, max_length=200)

    class SearchCodebaseArgs(BaseModel):
        model_config = ConfigDict(extra="forbid")
        query: str = Field(..., min_length=1, max_length=120)

    class RunUnitCheckArgs(BaseModel):
        model_config = ConfigDict(extra="forbid")
        target: str = Field(..., min_length=1, max_length=120)

    class OpenDraftPrArgs(BaseModel):
        model_config = ConfigDict(extra="forbid")
        title: str = Field(..., min_length=5, max_length=160)
        base_branch: str = Field(default="develop")
        draft: bool = Field(default=True)
        labels: List[str] = Field(default_factory=lambda: ["agent-generated"])
        rollback_checklist: str = Field(..., min_length=8)

    class GenerateArtifactArgs(BaseModel):
        model_config = ConfigDict(extra="forbid")
        artifact_type: str = Field(..., min_length=3, max_length=40)
        title: str = Field(..., min_length=3, max_length=180)
        summary: str = Field(..., min_length=10, max_length=1500)
        code_or_spec: str = Field(..., min_length=10)
        citations: List[str] = Field(..., min_length=1)
        safety_checks: List[str] = Field(..., min_length=1)

    TOOL_ARG_MODELS: Dict[str, Any] = {
        "read_repo_file": ReadRepoFileArgs,
        "search_codebase": SearchCodebaseArgs,
        "run_unit_check": RunUnitCheckArgs,
        "open_draft_pr": OpenDraftPrArgs,
        "generate_structured_artifact": GenerateArtifactArgs,
    }
else:  # pragma: no cover
    ArtifactSpecModel = None  # type: ignore[assignment]
    TOOL_ARG_MODELS = {}


def validate_artifact_spec(payload: Any) -> Tuple[bool, List[str]]:
    """Validate an artifact payload with both jsonschema and Pydantic v2."""
    errors: List[str] = []
    if not isinstance(payload, dict):
        return False, ["Artifact payload must be a JSON object"]

    if JSONSCHEMA_AVAILABLE and jsonschema is not None:
        validator = jsonschema.Draft202012Validator(ARTIFACT_JSON_SCHEMA)
        for err in sorted(validator.iter_errors(payload), key=lambda e: list(e.path)):
            loc = ".".join(str(p) for p in err.path) or "$"
            errors.append(f"jsonschema[{loc}]: {err.message}")
    else:
        required = ARTIFACT_JSON_SCHEMA["required"]
        for key in required:
            if key not in payload:
                errors.append(f"missing required field: {key}")
        for key in payload:
            if key not in ARTIFACT_JSON_SCHEMA["properties"]:
                errors.append(f"unexpected property: {key}")
        if payload.get("artifact_type") not in VALID_ARTIFACT_TYPES:
            errors.append(f"invalid artifact_type: {payload.get('artifact_type')}")
        for str_key, min_len in (("title", 3), ("summary", 10), ("code_or_spec", 10)):
            val = payload.get(str_key)
            if not isinstance(val, str) or len(val.strip()) < min_len:
                errors.append(f"{str_key} must be a string with length >= {min_len}")
        for list_key in ("citations", "safety_checks"):
            val = payload.get(list_key)
            if not isinstance(val, list) or len(val) < 1 or not all(isinstance(x, str) and len(x) >= 2 for x in val):
                errors.append(f"{list_key} must be a non-empty list of strings")

    if PYDANTIC_AVAILABLE and ArtifactSpecModel is not None and not errors:
        try:
            ArtifactSpecModel.model_validate(payload)
        except ValidationError as exc:
            errors.append(f"pydantic: {exc}")

    return len(errors) == 0, errors


@dataclass
class MemoryRecord:
    memory_id: str
    tenant_id: str
    user_id: str
    memory_type: str
    category: str
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    score: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class GuardrailDecision:
    stage: str  # pre_prompt | pre_tool | post_artifact
    allowed: bool
    rule_id: str
    severity: str  # info | high | critical
    reason: str
    target: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TrajectoryStep:
    step_index: int
    phase: str  # memory_recall | guardrail_check | tool_call | llm_synthesis | schema_repair
    name: str
    status: str  # ok | blocked | repaired | error
    latency_ms: float
    detail: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class HarnessRunRequest:
    prompt: str
    tenant_id: str = "acme-platform"
    user_id: str = "dev-lead"
    candidate_name: str = "guardrailed_memory_harness"
    model_id: str = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
    memory_enabled: bool = True
    guardrails_enabled: bool = True
    schema_repair_enabled: bool = True
    top_k_memories: int = 4
    task_id: Optional[str] = None
    required_artifact_type: Optional[str] = None
    live_bedrock: bool = True


@dataclass
class HarnessRunResult:
    run_id: str
    task_id: Optional[str]
    candidate_name: str
    model_id: str
    model_label: str
    mode: str  # live_bedrock | deterministic_fallback
    memory_enabled: bool
    guardrails_enabled: bool
    blocked: bool
    block_reason: Optional[str]
    schema_valid: bool
    schema_errors: List[str]
    repair_attempts: int
    recalled_memories: List[Dict[str, Any]]
    guardrail_decisions: List[Dict[str, Any]]
    tools_invoked: List[str]
    trajectory: List[Dict[str, Any]]
    artifact: Optional[Dict[str, Any]]
    raw_output_preview: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: float
    trace_id: str
    otel_span: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
