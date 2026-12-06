"""OpenTelemetry Helper for Agent Services."""

from typing import Any, Dict


OTLP_DEFAULT_ENDPOINT = "otel-collector.observability.svc:4317"


def build_genai_span_attributes(
    model_id: str,
    input_tokens: int,
    output_tokens: int,
    tenant_id: str,
    guardrail_blocked: bool = False,
) -> Dict[str, Any]:
    return {
        "gen_ai.system": "aws.bedrock",
        "gen_ai.request.model": model_id,
        "gen_ai.usage.input_tokens": input_tokens,
        "gen_ai.usage.output_tokens": output_tokens,
        "acme.tenant_id": tenant_id,
        "acme.guardrail.blocked": guardrail_blocked,
    }
