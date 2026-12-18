"""
DeepEval Integration Bridge for Claims Evaluation Workbench (D5-C)
Provides offline deterministic ToolCorrectnessMetric assertions and live BYOK
GEval criteria evaluation backed by resolved OpenAI-compatible endpoints.
"""

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from deepeval.metrics import GEval, ToolCorrectnessMetric
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase, SingleTurnParams, ToolCall
from openai import AsyncOpenAI, OpenAI

from claims_eval.model_client import resolve_fallback_models, resolve_llm_credentials

TOOL_NODE_TO_MCP_NAME: Dict[str, str] = {
    "load_claim": "get_claim_details",
    "calculate_payout": "calculate_payout",
    "retrieve_policy": "search_demo_policy",
}


class OfflineDeterministicToolLLM(DeepEvalBaseLLM):
    """Lightweight offline stub so deterministic ToolCorrectnessMetric needs no API key."""

    def load_model(self):
        return self

    def generate(self, prompt: str, **kwargs) -> str:
        return "{}"

    async def a_generate(self, prompt: str, **kwargs) -> str:
        return "{}"

    def get_model_name(self) -> str:
        return "offline-deterministic-tool-check"


class BYOKDeepEvalLLM(DeepEvalBaseLLM):
    """Custom DeepEval judge adapter backed by resolved external OR/BYOK endpoints."""

    def __init__(
        self,
        preferred_provider: str = "or",
        max_tokens: int = 8192,
        timeout_seconds: float = 90.0,
    ):
        self.preferred_provider = preferred_provider
        self.max_tokens = max_tokens
        self.timeout_seconds = timeout_seconds
        base_url, api_key, model_name = resolve_llm_credentials(preferred=preferred_provider)
        self.base_url = base_url
        self.api_key = api_key
        self.model_chain = resolve_fallback_models(model_name)
        super().__init__(model_name)

    def load_model(self):
        return OpenAI(
            base_url=self.base_url,
            api_key=self.api_key,
            timeout=self.timeout_seconds,
            max_retries=1,
        )

    def _clean_json(self, text: str) -> str:
        match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
        return match.group(1).strip() if match else text.strip()

    def _is_retryable(self, exc: Exception) -> bool:
        msg = f"{type(exc).__name__} {exc}".lower()
        return any(k in msg for k in ("429", "ratelimit", "timeout", "incomplete", "max_tokens"))

    def generate(self, prompt: str, schema: Optional[Any] = None, **kwargs) -> Any:
        client = self.load_model()
        last_exc: Optional[Exception] = None
        for idx, model_id in enumerate(self.model_chain):
            try:
                req_kwargs: Dict[str, Any] = {
                    "model": model_id,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.0,
                    "max_tokens": self.max_tokens,
                }
                if schema is not None:
                    req_kwargs["response_format"] = {"type": "json_object"}
                resp = client.chat.completions.create(**req_kwargs)
                raw = resp.choices[0].message.content or ""
                if not raw.strip():
                    raise RuntimeError("Empty content returned (likely token limit truncation).")
                if schema is not None:
                    return schema.model_validate_json(self._clean_json(raw))
                return raw
            except Exception as exc:
                last_exc = exc
                if self._is_retryable(exc) and idx < len(self.model_chain) - 1:
                    continue
                raise
        assert last_exc is not None
        raise last_exc

    async def a_generate(self, prompt: str, schema: Optional[Any] = None, **kwargs) -> Any:
        client = AsyncOpenAI(
            base_url=self.base_url,
            api_key=self.api_key,
            timeout=self.timeout_seconds,
            max_retries=1,
        )
        last_exc: Optional[Exception] = None
        try:
            for idx, model_id in enumerate(self.model_chain):
                try:
                    req_kwargs: Dict[str, Any] = {
                        "model": model_id,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.0,
                        "max_tokens": self.max_tokens,
                    }
                    if schema is not None:
                        req_kwargs["response_format"] = {"type": "json_object"}
                    resp = await client.chat.completions.create(**req_kwargs)
                    raw = resp.choices[0].message.content or ""
                    if not raw.strip():
                        raise RuntimeError("Empty content returned (likely token limit truncation).")
                    if schema is not None:
                        return schema.model_validate_json(self._clean_json(raw))
                    return raw
                except Exception as exc:
                    last_exc = exc
                    if self._is_retryable(exc) and idx < len(self.model_chain) - 1:
                        continue
                    raise
        finally:
            await client.close()
        assert last_exc is not None
        raise last_exc

    def get_model_name(self) -> str:
        return self.model_chain[0]


def route_trace_to_tools(route_trace: List[str]) -> List[str]:
    """Maps LangGraph execution node names to invoked domain/MCP tool names."""
    return [TOOL_NODE_TO_MCP_NAME[node] for node in route_trace if node in TOOL_NODE_TO_MCP_NAME]


def evaluate_tool_correctness(
    question: str,
    actual_output: str,
    called_tools: List[str],
    expected_tools: List[str],
) -> Tuple[float, bool]:
    """Runs deterministic DeepEval ToolCorrectnessMetric offline."""
    metric = ToolCorrectnessMetric(
        threshold=1.0,
        should_exact_match=True,
        model=OfflineDeterministicToolLLM(),
        include_reason=False,
    )
    tc = LLMTestCase(
        input=question,
        actual_output=actual_output or "(empty)",
        tools_called=[ToolCall(name=t) for t in called_tools],
        expected_tools=[ToolCall(name=t) for t in expected_tools],
    )
    metric.measure(tc)
    return float(metric.score or 0.0), bool(metric.is_successful())


def evaluate_geval_adherence(
    question: str,
    actual_output: str,
    context_items: List[str],
    preferred_provider: str = "or",
    judge_llm: Optional[DeepEvalBaseLLM] = None,
) -> Dict[str, Any]:
    """
    Runs DeepEval GEval checking neutral evidence adherence and non-adjudication
    against multi-source claim context.
    """
    llm = judge_llm or BYOKDeepEvalLLM(preferred_provider=preferred_provider)
    metric = GEval(
        name="ClaimsEvidenceAdherence",
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.CONTEXT,
        ],
        evaluation_steps=[
            "Check that all monetary numbers and claim attributes match the provided context without fabrication.",
            "Verify that policy citations accurately reflect the cited section rules.",
            "Confirm the response remains neutral and does not declare a binding coverage approval or denial ruling.",
        ],
        threshold=0.7,
        model=llm,
        async_mode=False,
    )
    tc = LLMTestCase(
        input=question,
        actual_output=actual_output,
        context=context_items,
    )
    metric.measure(tc)
    return {
        "score": round(float(metric.score or 0.0), 4),
        "passed": bool(metric.is_successful()),
        "reason": metric.reason or "",
    }
