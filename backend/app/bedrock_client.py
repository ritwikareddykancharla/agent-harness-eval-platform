"""AWS Bedrock Converse + Amazon Titan Embeddings V2 client with retry & cost accounting."""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

try:
    import boto3
    from botocore.config import Config as BotoConfig
    BOTO3_AVAILABLE = True
except ImportError:  # pragma: no cover
    BOTO3_AVAILABLE = False
    boto3 = None  # type: ignore[assignment]
    BotoConfig = None  # type: ignore[assignment]

try:
    from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential_jitter
    TENACITY_AVAILABLE = True
except ImportError:  # pragma: no cover - slim Lambda fallback
    TENACITY_AVAILABLE = False


CLAUDE_HAIKU_45_ID = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
NOVA_LITE_ID = "us.amazon.nova-lite-v1:0"
TITAN_EMBED_V2_ID = "amazon.titan-embed-text-v2:0"

MODEL_LABELS: Dict[str, str] = {
    CLAUDE_HAIKU_45_ID: "Claude Haiku 4.5",
    NOVA_LITE_ID: "Amazon Nova Lite",
    TITAN_EMBED_V2_ID: "Amazon Titan Embeddings V2",
}

# Published on-demand USD per 1M tokens (us-west-2)
MODEL_PRICING_PER_1M: Dict[str, Tuple[float, float]] = {
    CLAUDE_HAIKU_45_ID: (1.00, 5.00),
    NOVA_LITE_ID: (0.06, 0.24),
    TITAN_EMBED_V2_ID: (0.02, 0.00),
}


def compute_cost_usd(model_id: str, input_tokens: int, output_tokens: int) -> float:
    in_price, out_price = MODEL_PRICING_PER_1M.get(model_id, (1.00, 5.00))
    return round((input_tokens * in_price + output_tokens * out_price) / 1_000_000.0, 8)


def friendly_model_label(model_id: str) -> str:
    return MODEL_LABELS.get(model_id, model_id)


class BedrockClientError(RuntimeError):
    """Raised when Bedrock invocation fails after retries or credentials are absent."""


class BedrockRuntimeAdapter:
    """Thin production wrapper around AWS Bedrock Converse and Titan Embed V2."""

    def __init__(self, region_name: Optional[str] = None) -> None:
        self.region_name = region_name or os.getenv("AWS_REGION", "us-west-2")
        self._client: Any = None

    def _get_client(self) -> Any:
        if not BOTO3_AVAILABLE or boto3 is None:
            raise BedrockClientError("boto3 is not installed in this runtime")
        if self._client is None:
            cfg = BotoConfig(
                region_name=self.region_name,
                read_timeout=60,
                connect_timeout=10,
                retries={"max_attempts": 5, "mode": "adaptive"},
            )
            self._client = boto3.client("bedrock-runtime", config=cfg)
        return self._client

    def _converse_once(
        self,
        *,
        model_id: str,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 1200,
        temperature: float = 0.0,
    ) -> Dict[str, Any]:
        client = self._get_client()
        t0 = time.perf_counter()
        resp = client.converse(
            modelId=model_id,
            system=[{"text": system_prompt}],
            messages=[{"role": "user", "content": [{"text": user_prompt}]}],
            inferenceConfig={"maxTokens": max_tokens, "temperature": temperature},
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        blocks = resp.get("output", {}).get("message", {}).get("content", [])
        text_parts = [b["text"] for b in blocks if isinstance(b, dict) and "text" in b]
        usage = resp.get("usage", {})
        in_tok = int(usage.get("inputTokens", 0))
        out_tok = int(usage.get("outputTokens", 0))
        return {
            "text": "\n".join(text_parts).strip(),
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "cost_usd": compute_cost_usd(model_id, in_tok, out_tok),
            "latency_ms": round(latency_ms, 2),
            "stop_reason": resp.get("stopReason", "end_turn"),
        }

    def converse(
        self,
        *,
        model_id: str,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 1200,
        temperature: float = 0.0,
    ) -> Dict[str, Any]:
        if TENACITY_AVAILABLE:
            @retry(
                reraise=True,
                stop=stop_after_attempt(8),
                wait=wait_exponential_jitter(initial=2.0, max=35.0),
                retry=retry_if_exception_type(Exception),
            )
            def _run() -> Dict[str, Any]:
                return self._converse_once(
                    model_id=model_id,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )

            try:
                return _run()
            except Exception as exc:
                raise BedrockClientError(str(exc)) from exc
        else:  # pragma: no cover
            last_err: Optional[Exception] = None
            for attempt in range(3):
                try:
                    return self._converse_once(
                        model_id=model_id,
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        max_tokens=max_tokens,
                        temperature=temperature,
                    )
                except Exception as exc:
                    last_err = exc
                    time.sleep(0.8 * (attempt + 1))
            raise BedrockClientError(str(last_err)) from last_err

    def embed_text(self, text: str, dimensions: int = 256) -> Tuple[List[float], int, float]:
        """Generate a normalized 256-dim vector via Amazon Titan Embeddings V2."""
        client = self._get_client()
        payload = json.dumps(
            {
                "inputText": text[:7500],
                "dimensions": dimensions,
                "normalize": True,
            }
        )

        def _invoke() -> Dict[str, Any]:
            resp = client.invoke_model(
                modelId=TITAN_EMBED_V2_ID,
                contentType="application/json",
                accept="application/json",
                body=payload,
            )
            return json.loads(resp["body"].read().decode("utf-8"))

        if TENACITY_AVAILABLE:
            @retry(
                reraise=True,
                stop=stop_after_attempt(6),
                wait=wait_exponential_jitter(initial=1.5, max=20.0),
                retry=retry_if_exception_type(Exception),
            )
            def _run_embed() -> Dict[str, Any]:
                return _invoke()

            data = _run_embed()
        else:  # pragma: no cover
            data = _invoke()

        vec = [float(x) for x in data["embedding"]]
        tokens = int(data.get("inputTextTokenCount", max(1, len(text.split()))))
        cost = compute_cost_usd(TITAN_EMBED_V2_ID, tokens, 0)
        return vec, tokens, cost
