"""OpenTelemetry & Langfuse trajectory span capture for agent harness executions."""

from __future__ import annotations

import os
import time
import uuid
from typing import Any, Dict, List, Optional

try:
    from opentelemetry import trace as otel_trace
    from opentelemetry.sdk.trace import TracerProvider
    OTEL_AVAILABLE = True
except ImportError:  # pragma: no cover - slim Lambda fallback
    OTEL_AVAILABLE = False
    otel_trace = None  # type: ignore[assignment]
    TracerProvider = None  # type: ignore[assignment]

try:
    from langfuse import Langfuse
    LANGFUSE_SDK_AVAILABLE = True
except ImportError:  # pragma: no cover
    LANGFUSE_SDK_AVAILABLE = False
    Langfuse = None  # type: ignore[assignment]


class HarnessTelemetry:
    """Captures normalized gen_ai.* OpenTelemetry spans and optional Langfuse traces."""

    def __init__(self, service_name: str = "agent-harness-eval-platform") -> None:
        self.service_name = service_name
        self.otlp_endpoint = os.getenv(
            "OTEL_EXPORTER_OTLP_ENDPOINT",
            "otel-collector.observability.svc:4317",
        )
        self._tracer = None
        if OTEL_AVAILABLE and otel_trace is not None and TracerProvider is not None:
            provider = otel_trace.get_tracer_provider()
            if not isinstance(provider, TracerProvider):
                otel_trace.set_tracer_provider(TracerProvider())
            self._tracer = otel_trace.get_tracer(service_name)

        self._langfuse = None
        if (
            LANGFUSE_SDK_AVAILABLE
            and Langfuse is not None
            and os.getenv("LANGFUSE_PUBLIC_KEY")
            and os.getenv("LANGFUSE_SECRET_KEY")
        ):  # pragma: no cover
            try:
                self._langfuse = Langfuse()
            except Exception:
                self._langfuse = None

    def record_run_span(
        self,
        *,
        run_id: str,
        candidate_name: str,
        model_id: str,
        tenant_id: str,
        memory_enabled: bool,
        guardrails_enabled: bool,
        recalled_memory_ids: List[str],
        tools_invoked: List[str],
        blocked: bool,
        schema_valid: bool,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float,
        latency_ms: float,
    ) -> Dict[str, Any]:
        trace_id = uuid.uuid4().hex
        attributes: Dict[str, Any] = {
            "gen_ai.system": "aws.bedrock",
            "gen_ai.operation.name": "agent.harness.run",
            "gen_ai.request.model": model_id,
            "gen_ai.usage.input_tokens": input_tokens,
            "gen_ai.usage.output_tokens": output_tokens,
            "harness.run_id": run_id,
            "harness.candidate": candidate_name,
            "harness.tenant_id": tenant_id,
            "harness.memory.enabled": memory_enabled,
            "harness.memory.recalled_count": len(recalled_memory_ids),
            "harness.guardrails.enabled": guardrails_enabled,
            "harness.guardrails.blocked": blocked,
            "harness.schema.valid": schema_valid,
            "harness.tools.count": len(tools_invoked),
            "harness.cost_usd": round(cost_usd, 8),
            "harness.latency_ms": round(latency_ms, 2),
        }

        if self._tracer is not None:
            with self._tracer.start_as_current_span("agent.harness.run") as span:
                for k, v in attributes.items():
                    span.set_attribute(k, v)
                ctx = span.get_span_context()
                if ctx and ctx.trace_id:
                    trace_id = f"{ctx.trace_id:032x}"

        return {
            "trace_id": trace_id,
            "span_name": "agent.harness.run",
            "service_name": self.service_name,
            "otlp_endpoint": self.otlp_endpoint,
            "langfuse_enabled": self._langfuse is not None,
            "otel_sdk_active": self._tracer is not None,
            "timestamp_epoch": round(time.time(), 3),
            "attributes": attributes,
        }
