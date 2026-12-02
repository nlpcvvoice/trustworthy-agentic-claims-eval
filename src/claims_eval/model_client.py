"""
LLM & Observability Client for Claims Evaluation Workbench.
Provides 12-Factor credential resolution (env vars or external reference/),
constrained Pydantic summary generation, and graceful optional Langfuse tracing.
"""

import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field, ValidationError

from claims_eval.repository import _iter_reference_roots


class ModelClientConfigError(RuntimeError):
    """Raised when no valid LLM endpoint credentials are available."""


class ModelSummarizationError(RuntimeError):
    """Raised when LLM invocation fails, times out, or violates output schema."""


class SummaryDraft(BaseModel):
    """Strict output schema constraining LLM-generated prose summaries."""

    summary_statements: List[str] = Field(
        ...,
        min_length=1,
        max_length=5,
        description="Concise, objective summary sentences strictly reflecting provided verified facts.",
    )


def _extract_json_block(raw_text: str) -> str:
    """Strips optional Markdown code fences around a JSON payload."""
    match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", raw_text)
    if match:
        return match.group(1).strip()
    return raw_text.strip()


def _parse_key_value_or_json(content: str) -> Tuple[Optional[str], Optional[str]]:
    """Extracts baseURL and apiKey from JSON or key-value text files."""
    try:
        parsed = json.loads(content)
        if isinstance(parsed, dict):
            return parsed.get("baseURL"), parsed.get("apiKey")
    except json.JSONDecodeError:
        pass

    base_match = re.search(r'"baseURL"\s*:\s*"([^"]+)"', content)
    key_match = re.search(r'"apiKey"\s*:\s*"([^"]+)"', content)
    return (
        base_match.group(1) if base_match else None,
        key_match.group(1) if key_match else None,
    )


def resolve_llm_credentials(preferred: str = "qwen") -> Tuple[str, str, str]:
    """Resolves (base_url, api_key, model_name) from env vars or external reference/."""
    env_base = os.environ.get("LLM_BASE_URL")
    env_key = os.environ.get("LLM_API_KEY")
    env_model = os.environ.get("LLM_MODEL")
    if env_base and env_key:
        return env_base.rstrip("/"), env_key.strip(), env_model or "qwen3.8-27b"

    providers = [
        ("qwen3p8-27b", "qwen3.8-27b"),
        ("GLM5p3flash", "glm-5.3-flash"),
    ]
    if preferred.strip().lower() == "glm":
        providers.reverse()

    for root in _iter_reference_roots():
        for filename, default_model in providers:
            path = os.path.join(root, "reference", filename)
            if os.path.exists(path):
                with open(path, "r", encoding="utf-8") as f:
                    base_url, api_key = _parse_key_value_or_json(f.read())
                if base_url and api_key:
                    return base_url.rstrip("/"), api_key.strip(), env_model or default_model

    raise ModelClientConfigError(
        "Missing LLM credentials. Set LLM_BASE_URL/LLM_API_KEY or external reference files."
    )


def create_langfuse_observer() -> Tuple[Optional[Any], Optional[Any]]:
    """
    Initializes (langfuse_client, langchain_callback_handler) if credentials exist.
    Returns (None, None) cleanly when unconfigured so offline tests never break.
    """
    pk = os.environ.get("LANGFUSE_PUBLIC_KEY")
    sk = os.environ.get("LANGFUSE_SECRET_KEY")
    host = os.environ.get("LANGFUSE_HOST")

    if not (pk and sk and host):
        for root in _iter_reference_roots():
            ref_dir = os.path.join(root, "reference")
            pk_path = os.path.join(ref_dir, "LangFusePublicKey")
            sk_path = os.path.join(ref_dir, "LangFuseSecretKey")
            cfg_path = os.path.join(ref_dir, "langfuse_config.json")
            if os.path.exists(pk_path) and os.path.exists(sk_path):
                with open(pk_path, "r", encoding="utf-8") as f:
                    pk = pk or f.read().strip()
                with open(sk_path, "r", encoding="utf-8") as f:
                    sk = sk or f.read().strip()
                if not host and os.path.exists(cfg_path):
                    with open(cfg_path, "r", encoding="utf-8") as f:
                        host = json.load(f).get("host")
                break

    if not (pk and sk and host):
        return None, None

    try:
        from langfuse import Langfuse
        from langfuse.langchain import CallbackHandler

        os.environ.setdefault("LANGFUSE_PUBLIC_KEY", pk)
        os.environ.setdefault("LANGFUSE_SECRET_KEY", sk)
        os.environ.setdefault("LANGFUSE_HOST", host)
        client = Langfuse(public_key=pk, secret_key=sk, host=host)
        handler = CallbackHandler(public_key=pk)
        return client, handler
    except Exception:
        return None, None


def generate_claim_summary(
    facts: Dict[str, Any],
    calculation: Dict[str, Any],
    question: str,
    timeout_seconds: float = 60.0,
    preferred_provider: str = "qwen",
    callbacks: Optional[List[Any]] = None,
) -> List[str]:
    """
    Calls the configured real LLM strictly to draft human-readable summary statements
    from verified deterministic facts and calculation results.
    """
    base_url, api_key, model_name = resolve_llm_credentials(preferred=preferred_provider)

    schema = SummaryDraft.model_json_schema()
    llm = ChatOpenAI(
        base_url=base_url,
        api_key=api_key,
        model=model_name,
        temperature=0.0,
        timeout=timeout_seconds,
        max_retries=0,
        model_kwargs={
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "summary_draft",
                    "strict": True,
                    "schema": schema,
                },
            }
        },
    )

    system_msg = SystemMessage(
        content=(
            "You are a claims evidence summarizer. "
            "Draft 2 to 4 concise, neutral factual English sentences strictly based on the provided JSON facts and payout numbers. "
            "Do NOT invent facts, do NOT recalculate numbers, and do NOT issue denial or payment coverage rulings. "
            "Respond ONLY with JSON matching this schema:\n"
            f"{json.dumps(schema)}"
        )
    )
    human_msg = HumanMessage(
        content=(
            f"Question: {question}\n"
            f"Verified Facts: {json.dumps(facts)}\n"
            f"Deterministic Calculation: {json.dumps(calculation)}"
        )
    )

    invoke_config = {"callbacks": callbacks} if callbacks else {}
    try:
        response = llm.invoke([system_msg, human_msg], config=invoke_config)
    except Exception as exc:
        raise ModelSummarizationError(f"LLM invocation failed ({type(exc).__name__}): {exc}") from exc

    raw_text = response.content if isinstance(response.content, str) else str(response.content)
    cleaned = _extract_json_block(raw_text)

    try:
        validated = SummaryDraft.model_validate_json(cleaned)
    except ValidationError as exc:
        raise ModelSummarizationError(f"LLM output violated SummaryDraft schema: {exc}") from exc

    return validated.summary_statements
