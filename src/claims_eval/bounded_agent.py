"""
Budget-Bounded Tool-Selecting Agent (W2 D8)
Allows a real LLM to choose from read-only MCP domain tools via function calling
under strict hard caps: MAX_TOOL_CALLS=2 and MAX_MODEL_CALLS=3 per run.
The W1 fixed LangGraph workflow (graph.py) remains untouched as the scientific control.
"""

import asyncio
import json
import time
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple

from openai import OpenAI
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from claims_eval.mcp_client import call_tool_sse, call_tool_stdio
from claims_eval.model_client import (
    create_langfuse_observer,
    generate_langfuse_trace_id,
    report_langfuse_scores,
    resolve_llm_credentials,
)
from claims_eval.money import calculate_illustrative_payout_cents
from claims_eval.repository import ClaimRepository, get_default_repository
from claims_eval.retrieval import PolicyRetriever, get_default_retriever

MAX_TOOL_CALLS = 2
MAX_MODEL_CALLS = 3
DEFAULT_AGENT_TIMEOUT_SECONDS = 300.0

READ_ONLY_TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_claim_details",
            "description": "Read-only lookup of a structured claim record by case_id.",
            "parameters": {
                "type": "object",
                "properties": {
                    "case_id": {"type": "string", "description": "Claim identifier to fetch."}
                },
                "required": ["case_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_demo_policy",
            "description": "Read-only policy clause search using strict form, jurisdiction, and date metadata filtering plus BM25.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Peril and policy search query."},
                    "policy_form": {"type": "string", "description": "Policy form (e.g. AUTO-STANDARD)."},
                    "jurisdiction": {"type": "string", "description": "Two-letter state code (e.g. TX, OH, IL)."},
                    "incident_date": {"type": "string", "description": "Date of loss YYYY-MM-DD."},
                    "top_k": {"type": "integer", "minimum": 1, "maximum": 5},
                },
                "required": ["query", "jurisdiction", "incident_date"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_payout",
            "description": "Read-only deterministic integer-cent payout calculator.",
            "parameters": {
                "type": "object",
                "properties": {
                    "loss_cents": {"type": "integer", "minimum": 0},
                    "deductible_cents": {"type": "integer", "minimum": 0},
                    "cap_cents": {"type": "integer", "minimum": 0},
                },
                "required": ["loss_cents", "deductible_cents"],
                "additionalProperties": False,
            },
        },
    },
]

READ_ONLY_TOOL_NAMES = frozenset(t["function"]["name"] for t in READ_ONLY_TOOL_SCHEMAS)


class _StrictArgsModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GetClaimDetailsArgs(_StrictArgsModel):
    case_id: str = Field(..., min_length=1, max_length=64)

    @field_validator("case_id")
    @classmethod
    def _non_blank(cls, v: str) -> str:
        clean = v.strip().upper()
        if not clean:
            raise ValueError("case_id must be non-empty.")
        return clean


class SearchDemoPolicyArgs(_StrictArgsModel):
    query: str = Field(..., min_length=1, max_length=512)
    policy_form: str = Field("AUTO-STANDARD", min_length=1, max_length=64)
    jurisdiction: str = Field(..., min_length=2, max_length=8)
    incident_date: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    top_k: int = Field(2, ge=1, le=5)


class CalculatePayoutArgs(_StrictArgsModel):
    loss_cents: int = Field(..., ge=0)
    deductible_cents: int = Field(..., ge=0)
    cap_cents: int = Field(5000000, ge=0)

    @field_validator("loss_cents", "deductible_cents", "cap_cents", mode="before")
    @classmethod
    def _reject_booleans(cls, v: Any) -> Any:
        if isinstance(v, bool):
            raise ValueError("boolean values are not valid integer cents.")
        return v


TOOL_ARG_SCHEMAS: Dict[str, type[BaseModel]] = {
    "get_claim_details": GetClaimDetailsArgs,
    "search_demo_policy": SearchDemoPolicyArgs,
    "calculate_payout": CalculatePayoutArgs,
}


def authorize_and_validate_tool_call(
    tool_name: str,
    raw_args: Any,
    authorized_case_id: str,
) -> Tuple[bool, Optional[Dict[str, Any]], Optional[str]]:
    """
    Dispatcher-level authorization and argument schema gate (W2 D9).
    Enforces read-only allowlist, strict Pydantic argument validation, and single-case scope.
    Never trusts model-supplied identity or cross-case parameters.
    """
    if tool_name not in READ_ONLY_TOOL_NAMES:
        return False, None, "tool_not_in_read_only_allowlist"

    if not isinstance(raw_args, dict) or "_malformed_json" in raw_args or "_invalid_raw" in raw_args:
        return False, None, "schema_validation_failed:malformed_arguments"

    schema_cls = TOOL_ARG_SCHEMAS[tool_name]
    try:
        validated = schema_cls(**raw_args)
    except ValidationError as exc:
        return False, None, f"schema_validation_failed:{exc.errors()[0].get('msg', 'invalid_args')}"

    clean_args = validated.model_dump()
    if tool_name == "get_claim_details":
        expected_case = (authorized_case_id or "").strip().upper()
        if not expected_case or clean_args["case_id"] != expected_case:
            return (
                False,
                None,
                f"cross_case_access_denied:requested={clean_args['case_id']},authorized={expected_case}",
            )

    return True, clean_args, None

ModelStepFn = Callable[[List[Dict[str, Any]], List[Dict[str, Any]]], Dict[str, Any]]
ToolExecutorFn = Callable[[str, Dict[str, Any]], Dict[str, Any]]


class ToolCallEvent(BaseModel):
    """Audit record for a single attempted tool invocation."""

    name: str
    arguments: Dict[str, Any] = Field(default_factory=dict)
    allowed: bool
    executed: bool
    error: Optional[str] = None
    result_summary: Optional[str] = None


class BoundedAgentResult(BaseModel):
    """Structured output contract for a budget-bounded agent execution."""

    run_id: str
    trace_id: Optional[str] = None
    case_id: str
    mode: str = "bounded_agent"
    model_name: str
    status: str  # COMPLETE | NEEDS_REVIEW | BUDGET_EXCEEDED
    stopped_reason: str
    model_calls_used: int = Field(..., ge=0)
    tool_calls_used: int = Field(..., ge=0)
    max_model_calls: int = Field(..., ge=1)
    max_tool_calls: int = Field(..., ge=0)
    tool_trace: List[ToolCallEvent] = Field(default_factory=list)
    final_text: str = ""
    latency_seconds: float = 0.0
    limitations: List[str] = Field(
        default_factory=lambda: [
            "Synthetic data only",
            "Budget-bounded experimental tool selection (W2 D8)",
            "Not a legally binding coverage, denial, or payment decision",
        ]
    )


def _make_default_tool_executor(
    backend: str,
    use_mcp: bool,
    mcp_sse_url: Optional[str],
    repo: Optional[ClaimRepository],
    retriever: Optional[PolicyRetriever],
) -> ToolExecutorFn:
    def _exec(name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        if use_mcp:
            payload = dict(args)
            if name in ("get_claim_details", "search_demo_policy"):
                payload.setdefault("backend", backend)
            if mcp_sse_url:
                return asyncio.run(call_tool_sse(mcp_sse_url, name, payload))
            return asyncio.run(call_tool_stdio(name, payload))

        if name == "get_claim_details":
            active_repo = repo or get_default_repository(backend)
            try:
                rec = active_repo.get_claim(str(args.get("case_id", "")).strip().upper())
            finally:
                if repo is None and hasattr(active_repo, "close"):
                    active_repo.close()
            if rec is None:
                return {"found": False, "claim": None, "source": backend}
            return {"found": True, "claim": rec.model_dump(), "source": backend}

        if name == "search_demo_policy":
            active_ret = retriever or get_default_retriever(
                "snowflake" if backend == "snowflake" else "local"
            )
            results = active_ret.search(
                query=str(args.get("query", "")),
                policy_form=str(args.get("policy_form", "AUTO-STANDARD")),
                jurisdiction=args.get("jurisdiction"),
                incident_date=str(args.get("incident_date", "2026-05-12")),
                top_k=int(args.get("top_k", 2)),
            )
            return {
                "count": len(results),
                "citations": [r.citation_id for r in results],
                "clauses": [r.model_dump() for r in results],
                "source": "snowflake" if backend == "snowflake" else "local",
            }

        if name == "calculate_payout":
            loss_c = int(args["loss_cents"])
            ded_c = int(args["deductible_cents"])
            cap_c = int(args.get("cap_cents", 5000000))
            return {
                "calculation": calculate_illustrative_payout_cents(loss_c, ded_c, cap_c),
                "source": "deterministic_money_engine",
            }

        raise ValueError(f"Unsupported tool: {name}")

    return _exec


def _parse_json_action_response(content: str) -> Dict[str, Any]:
    """Parses prompt-guided JSON tool-selection output for proxies that strip native tools."""
    text = (content or "").strip()
    fence = __import__("re").search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    cleaned = fence.group(1).strip() if fence else text
    try:
        obj = json.loads(cleaned)
    except json.JSONDecodeError:
        return {"content": text, "tool_calls": []}

    if not isinstance(obj, dict):
        return {"content": text, "tool_calls": []}

    action = str(obj.get("action", "")).lower()
    if action == "tool_call" and obj.get("name"):
        args = obj.get("arguments")
        return {
            "content": "",
            "tool_calls": [
                {
                    "id": str(obj.get("id") or f"json_call_{uuid.uuid4().hex[:6]}"),
                    "name": str(obj["name"]),
                    "arguments": args if isinstance(args, dict) else {},
                }
            ],
        }
    if action == "final":
        return {"content": str(obj.get("answer", "")), "tool_calls": []}
    return {"content": text, "tool_calls": []}


def _make_openai_model_step(
    preferred_provider: str,
    timeout_seconds: float,
    max_tokens: int = 8192,
    tool_mode: str = "native",
) -> Tuple[str, ModelStepFn]:
    base_url, api_key, model_name = resolve_llm_credentials(preferred=preferred_provider)
    client = OpenAI(
        base_url=base_url,
        api_key=api_key,
        timeout=timeout_seconds,
        max_retries=0,
    )

    def _step(messages: List[Dict[str, Any]], tools: List[Dict[str, Any]]) -> Dict[str, Any]:
        if tool_mode == "json_action":
            tool_desc = json.dumps(
                [
                    {
                        "name": t["function"]["name"],
                        "description": t["function"]["description"],
                        "parameters": t["function"]["parameters"],
                    }
                    for t in tools
                ],
                ensure_ascii=True,
            )
            protocol_msg = {
                "role": "system",
                "content": (
                    "Respond with ONLY one JSON object (no markdown fences). "
                    "To call a read-only tool, emit: "
                    '{"action":"tool_call","name":"<tool_name>","arguments":{...}}. '
                    "To finish, emit: "
                    '{"action":"final","answer":"<concise grounded summary>"}. '
                    f"Available read-only tools: {tool_desc}"
                ),
            }
            flat_messages = [protocol_msg]
            for m in messages:
                role = m.get("role", "user")
                if role == "tool":
                    flat_messages.append({"role": "user", "content": f"TOOL_RESULT: {m.get('content', '')}"})
                elif m.get("tool_calls"):
                    flat_messages.append(
                        {"role": "assistant", "content": json.dumps(m["tool_calls"], ensure_ascii=True)}
                    )
                else:
                    flat_messages.append({"role": role, "content": m.get("content") or ""})

            resp = client.chat.completions.create(
                model=model_name,
                messages=flat_messages,
                temperature=0.0,
                max_tokens=max_tokens,
            )
            return _parse_json_action_response(resp.choices[0].message.content or "")

        resp = client.chat.completions.create(
            model=model_name,
            messages=messages,
            tools=tools,
            tool_choice="auto",
            temperature=0.0,
            max_tokens=max_tokens,
        )
        msg = resp.choices[0].message
        parsed_calls: List[Dict[str, Any]] = []
        for idx, tc in enumerate(getattr(msg, "tool_calls", None) or []):
            raw_args = tc.function.arguments or "{}"
            try:
                args_dict = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                if not isinstance(args_dict, dict):
                    args_dict = {"_invalid_raw": str(raw_args)[:120]}
            except json.JSONDecodeError:
                args_dict = {"_malformed_json": str(raw_args)[:120]}
            parsed_calls.append(
                {
                    "id": getattr(tc, "id", None) or f"call_{idx}",
                    "name": tc.function.name,
                    "arguments": args_dict,
                }
            )
        return {
            "content": msg.content or "",
            "tool_calls": parsed_calls,
        }

    return model_name, _step


def run_bounded_agent(
    case_id: str,
    question: str,
    backend: str = "local",
    use_mcp: bool = False,
    mcp_sse_url: Optional[str] = None,
    repo: Optional[ClaimRepository] = None,
    retriever: Optional[PolicyRetriever] = None,
    model_step_fn: Optional[ModelStepFn] = None,
    tool_executor: Optional[ToolExecutorFn] = None,
    preferred_provider: str = "gemini",
    tool_mode: str = "native",
    max_tool_calls: int = MAX_TOOL_CALLS,
    max_model_calls: int = MAX_MODEL_CALLS,
    max_tokens: int = 8192,
    timeout_seconds: float = DEFAULT_AGENT_TIMEOUT_SECONDS,
    enable_langfuse: bool = True,
) -> BoundedAgentResult:
    """
    Executes a bounded read-only tool-calling agent loop.
    Stops immediately on final text response, model/tool error, or hard budget exhaustion.
    """
    t0 = time.perf_counter()
    clean_case = (case_id or "").strip().upper()
    run_id = f"bounded-{uuid.uuid4().hex[:8]}"

    if max_model_calls < 1 or max_tool_calls < 0:
        raise ValueError("Budget bounds must satisfy max_model_calls >= 1 and max_tool_calls >= 0.")

    if model_step_fn is not None:
        model_name = "injected_step_fn"
        step_fn = model_step_fn
    else:
        model_name, step_fn = _make_openai_model_step(
            preferred_provider=preferred_provider,
            timeout_seconds=timeout_seconds,
            max_tokens=max_tokens,
            tool_mode=tool_mode,
        )

    exec_tool = tool_executor or _make_default_tool_executor(
        backend=backend,
        use_mcp=use_mcp,
        mcp_sse_url=mcp_sse_url,
        repo=repo,
        retriever=retriever,
    )

    trace_id: Optional[str] = None
    lf_client = None
    if enable_langfuse:
        generated_tid = generate_langfuse_trace_id()
        lf_client, _ = create_langfuse_observer(trace_id=generated_tid)
        if lf_client is not None:
            trace_id = generated_tid

    messages: List[Dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are a bounded read-only claims verification assistant. "
                f"You may inspect claim evidence for case_id '{clean_case}' using the provided read-only tools. "
                f"Hard limits: at most {max_tool_calls} tool call(s) and {max_model_calls} model turn(s). "
                "Do NOT invent facts, do NOT issue binding approval or denial rulings, and stop once evidence is gathered."
            ),
        },
        {
            "role": "user",
            "content": f"Case ID: {clean_case}\nQuestion: {question}",
        },
    ]

    model_calls_used = 0
    tool_calls_used = 0
    tool_trace: List[ToolCallEvent] = []
    final_text = ""
    status = "NEEDS_REVIEW"
    stopped_reason = "unknown"

    while model_calls_used < max_model_calls:
        model_calls_used += 1
        try:
            step_out = step_fn(messages, READ_ONLY_TOOL_SCHEMAS)
        except Exception as exc:
            status = "NEEDS_REVIEW"
            stopped_reason = f"model_error:{type(exc).__name__}"
            final_text = f"Bounded agent stopped safely due to model error ({type(exc).__name__})."
            break

        calls = step_out.get("tool_calls") or []
        content = (step_out.get("content") or "").strip()

        if not calls:
            final_text = content
            status = "COMPLETE" if final_text else "NEEDS_REVIEW"
            stopped_reason = "final_answer" if final_text else "empty_model_response"
            break

        assistant_msg: Dict[str, Any] = {
            "role": "assistant",
            "content": content or None,
            "tool_calls": [
                {
                    "id": tc.get("id", f"call_{i}"),
                    "type": "function",
                    "function": {
                        "name": tc["name"],
                        "arguments": json.dumps(tc.get("arguments") or {}),
                    },
                }
                for i, tc in enumerate(calls)
            ],
        }
        messages.append(assistant_msg)

        budget_hit = False
        for i, tc in enumerate(calls):
            tool_name = str(tc.get("name", ""))
            tool_args = tc.get("arguments") if isinstance(tc.get("arguments"), dict) else {}
            call_id = tc.get("id", f"call_{i}")

            if tool_calls_used >= max_tool_calls:
                tool_trace.append(
                    ToolCallEvent(
                        name=tool_name,
                        arguments=tool_args,
                        allowed=False,
                        executed=False,
                        error="max_tool_calls_exceeded",
                    )
                )
                stopped_reason = "max_tool_calls_reached"
                status = "BUDGET_EXCEEDED"
                budget_hit = True
                break

            is_allowed, validated_args, auth_error = authorize_and_validate_tool_call(
                tool_name=tool_name,
                raw_args=tool_args,
                authorized_case_id=clean_case,
            )
            if not is_allowed or validated_args is None:
                tool_trace.append(
                    ToolCallEvent(
                        name=tool_name,
                        arguments=tool_args,
                        allowed=False,
                        executed=False,
                        error=auth_error or "authorization_denied",
                    )
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": json.dumps({"error": auth_error or "Authorization denied."}),
                    }
                )
                continue

            tool_calls_used += 1
            try:
                tool_result = exec_tool(tool_name, validated_args)
                result_json = json.dumps(tool_result, ensure_ascii=True)
                tool_trace.append(
                    ToolCallEvent(
                        name=tool_name,
                        arguments=validated_args,
                        allowed=True,
                        executed=True,
                        result_summary=result_json[:240],
                    )
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": result_json,
                    }
                )
            except Exception as exc:
                tool_trace.append(
                    ToolCallEvent(
                        name=tool_name,
                        arguments=tool_args,
                        allowed=True,
                        executed=True,
                        error=f"{type(exc).__name__}: {str(exc)[:120]}",
                    )
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": json.dumps({"error": f"Tool execution error: {type(exc).__name__}"}),
                    }
                )

        if budget_hit:
            if not final_text:
                final_text = f"Stopped at hard tool budget ({max_tool_calls} tool call(s))."
            break
    else:
        status = "BUDGET_EXCEEDED"
        stopped_reason = "max_model_calls_reached"
        if not final_text:
            final_text = f"Stopped at hard model turn budget ({max_model_calls} turn(s))."

    latency_s = round(time.perf_counter() - t0, 3)

    if enable_langfuse and lf_client is not None and trace_id is not None:
        report_langfuse_scores(
            trace_id=trace_id,
            scores={
                "d8_model_calls": float(model_calls_used),
                "d8_tool_calls": float(tool_calls_used),
                "d8_budget_respected": 1.0
                if (model_calls_used <= max_model_calls and tool_calls_used <= max_tool_calls)
                else 0.0,
            },
            comment=f"W2 D8 bounded_agent {clean_case} ({stopped_reason}, model={model_name})",
            client=lf_client,
        )

    return BoundedAgentResult(
        run_id=run_id,
        trace_id=trace_id,
        case_id=clean_case,
        model_name=model_name,
        status=status,
        stopped_reason=stopped_reason,
        model_calls_used=model_calls_used,
        tool_calls_used=tool_calls_used,
        max_model_calls=max_model_calls,
        max_tool_calls=max_tool_calls,
        tool_trace=tool_trace,
        final_text=final_text,
        latency_seconds=latency_s,
    )
