"""
RAGAS Evaluation Bridge for Policy RAG (D4)
Decouples retrieval quality (Context Precision) from generation grounding (Faithfulness),
backed by real BYOK LLM judging and optional Langfuse score reporting.
"""

import asyncio
from typing import Any, Dict, List, Optional

import instructor
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import ContextPrecisionWithoutReference, Faithfulness

from claims_eval.model_client import (
    report_langfuse_scores,
    resolve_fallback_models,
    resolve_llm_credentials,
)


def build_ragas_judge_llm(
    preferred_provider: str = "or",
    timeout_seconds: float = 120.0,
    max_tokens: int = 8192,
    model_override: Optional[str] = None,
):
    """Creates a RAGAS LLM judge backed by our resolved BYOK OpenAI-compatible endpoint."""
    base_url, api_key, model_name = resolve_llm_credentials(preferred=preferred_provider)
    async_client = AsyncOpenAI(
        base_url=base_url,
        api_key=api_key,
        timeout=timeout_seconds,
        max_retries=1,
    )
    return llm_factory(
        model_override or model_name,
        provider="openai",
        client=async_client,
        mode=instructor.Mode.JSON,
        max_tokens=max_tokens,
    )


def evaluate_rag_sample(
    user_input: str,
    response_text: str,
    retrieved_contexts: List[str],
    judge_llm: Optional[Any] = None,
    preferred_provider: str = "or",
    langfuse_trace_id: Optional[str] = None,
    report_to_langfuse: bool = True,
    langfuse_comment: Optional[str] = None,
) -> Dict[str, float]:
    """
    Scores a single RAG execution across Faithfulness and Context Precision.
    Runs both metrics within a single event loop so the shared async HTTP client stays valid,
    and optionally reports scores back to Langfuse when langfuse_trace_id is provided.
    """
    if not retrieved_contexts or not (response_text or "").strip():
        return {"faithfulness": 0.0, "context_precision": 0.0}

    async def _run_with_llm(llm: Any) -> Dict[str, float]:
        faithfulness_metric = Faithfulness(llm=llm)
        precision_metric = ContextPrecisionWithoutReference(llm=llm)
        try:
            f_res = await faithfulness_metric.ascore(
                user_input=user_input,
                response=response_text,
                retrieved_contexts=retrieved_contexts,
            )
            p_res = await precision_metric.ascore(
                user_input=user_input,
                response=response_text,
                retrieved_contexts=retrieved_contexts,
            )
            return {
                "faithfulness": round(float(f_res.value), 4),
                "context_precision": round(float(p_res.value), 4),
            }
        finally:
            if judge_llm is None and hasattr(llm, "client") and hasattr(llm.client, "close"):
                try:
                    await llm.client.close()
                except Exception:
                    pass

    async def _run_eval() -> Dict[str, float]:
        if judge_llm is not None:
            return await _run_with_llm(judge_llm)

        _, _, primary_model = resolve_llm_credentials(preferred=preferred_provider)
        model_chain = resolve_fallback_models(primary_model)
        last_exc: Optional[Exception] = None
        for idx, active_model in enumerate(model_chain):
            llm = build_ragas_judge_llm(
                preferred_provider=preferred_provider,
                model_override=active_model,
            )
            try:
                return await _run_with_llm(llm)
            except Exception as exc:
                last_exc = exc
                err_text = f"{type(exc).__name__} {exc}".lower()
                is_retryable = (
                    "429" in err_text
                    or "ratelimit" in err_text
                    or "incompleteoutput" in err_text
                    or "max_tokens" in err_text
                )
                if is_retryable and idx < len(model_chain) - 1:
                    continue
                raise
        assert last_exc is not None
        raise last_exc

    scores = asyncio.run(_run_eval())
    if langfuse_trace_id and report_to_langfuse:
        report_langfuse_scores(
            trace_id=langfuse_trace_id,
            scores={
                "ragas_faithfulness": scores["faithfulness"],
                "ragas_context_precision": scores["context_precision"],
            },
            comment=langfuse_comment or "RAGAS Policy RAG Evaluation",
        )
    return scores
