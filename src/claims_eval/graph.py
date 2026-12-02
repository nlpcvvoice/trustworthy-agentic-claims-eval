"""
Controlled LangGraph Claims Evidence Workflow (D3)
Fixed state-machine routing:
    START -> load_claim -> validate_claim -> [flag_review -> END | calculate_payout -> draft_summary -> END]
Facts and integer-cent calculations remain strictly code-owned; LLM prose is isolated to summary_statements.
"""

import asyncio
import uuid
from typing import Any, Callable, Dict, List, Optional, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

from claims_eval.baseline import (
    extract_claim_facts,
    format_deterministic_summary,
    validate_claim_record,
)
from claims_eval.mcp_client import call_tool_stdio
from claims_eval.model_client import create_langfuse_observer, generate_claim_summary
from claims_eval.money import calculate_illustrative_payout_cents, parse_dollar_to_cents
from claims_eval.repository import ClaimRepository, get_default_repository
from claims_eval.schemas import (
    ClaimEvidenceInput,
    ClaimEvidenceOutput,
    IllustrativePayout,
    ProcessingStatus,
    SyntheticClaimRecord,
)

SummarizerFn = Callable[..., List[str]]


class ClaimGraphState(TypedDict):
    """Typed state carried across controlled LangGraph workflow nodes."""

    run_id: str
    case_id: str
    question: str
    backend: str
    use_mcp: bool
    record: Optional[SyntheticClaimRecord]
    facts: Dict[str, Any]
    missing_or_conflicting_fields: List[str]
    calculation: Optional[Dict[str, Any]]
    summary_statements: List[str]
    limitations: List[str]
    status: str
    route_trace: List[str]


def build_claims_graph(
    repo: Optional[ClaimRepository] = None,
    summarizer: Optional[SummarizerFn] = None,
    preferred_provider: str = "qwen",
    timeout_seconds: float = 60.0,
):
    """Builds and compiles the controlled LangGraph claims verification workflow."""
    active_summarizer = summarizer or (
        lambda facts, calculation, question, callbacks=None: generate_claim_summary(
            facts=facts,
            calculation=calculation,
            question=question,
            timeout_seconds=timeout_seconds,
            preferred_provider=preferred_provider,
            callbacks=callbacks,
        )
    )

    def load_claim(state: ClaimGraphState) -> Dict[str, Any]:
        case_id = state["case_id"].strip().upper()
        trace = list(state.get("route_trace", [])) + ["load_claim"]
        record: Optional[SyntheticClaimRecord] = None

        if state.get("use_mcp"):
            res = asyncio.run(
                call_tool_stdio("get_claim_details", {"case_id": case_id, "backend": state["backend"]})
            )
            if res.get("found") and res.get("claim"):
                record = SyntheticClaimRecord(**res["claim"])
        elif repo is not None:
            record = repo.get_claim(case_id)
        else:
            managed_repo = get_default_repository(state["backend"])
            try:
                record = managed_repo.get_claim(case_id)
            finally:
                if hasattr(managed_repo, "close"):
                    managed_repo.close()

        facts = extract_claim_facts(record) if record else {}
        return {
            "case_id": case_id,
            "record": record,
            "facts": facts,
            "route_trace": trace,
        }

    def validate_claim(state: ClaimGraphState) -> Dict[str, Any]:
        trace = list(state.get("route_trace", [])) + ["validate_claim"]
        record = state.get("record")
        if record is None:
            return {
                "missing_or_conflicting_fields": ["case_not_found"],
                "route_trace": trace,
            }
        issues = validate_claim_record(record)
        return {
            "missing_or_conflicting_fields": issues,
            "route_trace": trace,
        }

    def route_after_validation(state: ClaimGraphState) -> str:
        if state.get("missing_or_conflicting_fields"):
            return "flag_review"
        return "calculate_payout"

    def flag_review(state: ClaimGraphState) -> Dict[str, Any]:
        trace = list(state.get("route_trace", [])) + ["flag_review"]
        issues = state.get("missing_or_conflicting_fields", [])
        if issues == ["case_not_found"]:
            msg = f"Claim case '{state['case_id']}' was not found in the repository registry."
        else:
            msg = f"Automated verification flagged {len(issues)} issue(s) requiring human adjuster review."
        return {
            "status": ProcessingStatus.NEEDS_REVIEW.value,
            "calculation": None,
            "summary_statements": [msg],
            "route_trace": trace,
        }

    def calculate_payout(state: ClaimGraphState) -> Dict[str, Any]:
        trace = list(state.get("route_trace", [])) + ["calculate_payout"]
        record = state["record"]
        assert record is not None

        loss_cents = parse_dollar_to_cents(record.loss_amount_dollars)
        deductible_cents = parse_dollar_to_cents(record.deductible_dollars)
        cap_cents = parse_dollar_to_cents(record.coverage_limit_dollars)

        if state.get("use_mcp"):
            res = asyncio.run(
                call_tool_stdio(
                    "calculate_payout",
                    {"loss_cents": loss_cents, "deductible_cents": deductible_cents, "cap_cents": cap_cents},
                )
            )
            payout_dict = res["calculation"]
        else:
            payout_dict = calculate_illustrative_payout_cents(loss_cents, deductible_cents, cap_cents)

        validated_payout = IllustrativePayout(**payout_dict)
        return {
            "calculation": validated_payout.model_dump(),
            "route_trace": trace,
        }

    def draft_summary(state: ClaimGraphState, config: RunnableConfig) -> Dict[str, Any]:
        trace = list(state.get("route_trace", [])) + ["draft_summary"]
        limitations = list(state.get("limitations", []))
        callbacks = config.get("callbacks") if config else None

        try:
            statements = active_summarizer(
                state["facts"],
                state["calculation"],
                state["question"],
                callbacks=callbacks,
            )
        except Exception as exc:
            # Graceful fallback preserves deterministic facts & math when LLM fails or times out
            record = state["record"]
            assert record is not None and state["calculation"] is not None
            statements = format_deterministic_summary(record, state["calculation"])
            limitations.append(f"Model summary fallback triggered ({type(exc).__name__}); deterministic summary used.")

        return {
            "status": ProcessingStatus.COMPLETE.value,
            "summary_statements": statements,
            "limitations": limitations,
            "route_trace": trace,
        }

    workflow = StateGraph(ClaimGraphState)
    workflow.add_node("load_claim", load_claim)
    workflow.add_node("validate_claim", validate_claim)
    workflow.add_node("flag_review", flag_review)
    workflow.add_node("calculate_payout", calculate_payout)
    workflow.add_node("draft_summary", draft_summary)

    workflow.add_edge(START, "load_claim")
    workflow.add_edge("load_claim", "validate_claim")
    workflow.add_conditional_edges(
        "validate_claim",
        route_after_validation,
        {
            "flag_review": "flag_review",
            "calculate_payout": "calculate_payout",
        },
    )
    workflow.add_edge("flag_review", END)
    workflow.add_edge("calculate_payout", "draft_summary")
    workflow.add_edge("draft_summary", END)

    return workflow.compile()


def run_agent_investigation(
    claim_input: ClaimEvidenceInput,
    backend: str = "local",
    use_mcp: bool = False,
    repo: Optional[ClaimRepository] = None,
    summarizer: Optional[SummarizerFn] = None,
    preferred_provider: str = "qwen",
    enable_langfuse: bool = True,
    trace_tags: Optional[List[str]] = None,
) -> ClaimEvidenceOutput:
    """Executes the controlled LangGraph workflow and returns a validated ClaimEvidenceOutput."""
    run_id = f"agent-{uuid.uuid4().hex[:8]}"
    compiled_graph = build_claims_graph(
        repo=repo,
        summarizer=summarizer,
        preferred_provider=preferred_provider,
    )

    default_limitations = [
        "Synthetic data only",
        "Deterministic illustrative calculation",
        "Not a legally binding coverage, denial, or payment decision",
    ]
    initial_state: ClaimGraphState = {
        "run_id": run_id,
        "case_id": claim_input.case_id.strip().upper(),
        "question": claim_input.question or "Verify claim evidence and calculate illustrative payout",
        "backend": backend,
        "use_mcp": use_mcp,
        "record": None,
        "facts": {},
        "missing_or_conflicting_fields": [],
        "calculation": None,
        "summary_statements": [],
        "limitations": default_limitations,
        "status": ProcessingStatus.NEEDS_REVIEW.value,
        "route_trace": [],
    }

    langfuse_client = None
    run_config: Dict[str, Any] = {"run_name": f"claims-eval-{initial_state['case_id']}"}
    if trace_tags:
        run_config["tags"] = trace_tags

    if enable_langfuse:
        langfuse_client, handler = create_langfuse_observer()
        if handler is not None:
            run_config["callbacks"] = [handler]

    try:
        final_state = compiled_graph.invoke(initial_state, config=run_config)
    finally:
        if langfuse_client is not None:
            try:
                langfuse_client.flush()
            except Exception:
                pass

    calc_obj = IllustrativePayout(**final_state["calculation"]) if final_state.get("calculation") else None
    return ClaimEvidenceOutput(
        run_id=run_id,
        case_id=final_state["case_id"],
        mode="agent_workflow",
        status=ProcessingStatus(final_state["status"]),
        facts=final_state.get("facts", {}),
        calculation=calc_obj,
        missing_or_conflicting_fields=final_state.get("missing_or_conflicting_fields", []),
        summary_statements=final_state.get("summary_statements", []),
        limitations=final_state.get("limitations", default_limitations),
    )


if __name__ == "__main__":
    import sys

    cid = sys.argv[1] if len(sys.argv) > 1 else "CASE-001"
    b_end = sys.argv[2] if len(sys.argv) > 2 else "local"
    out = run_agent_investigation(
        ClaimEvidenceInput(case_id=cid),
        backend=b_end,
        trace_tags=["d3-cli", b_end],
    )
    print(out.model_dump_json(indent=2))
