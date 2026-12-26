"""
Trajectory Constraint Grader (W2 D10)
Evaluates how an agent invoked tools (process quality), not just its final answer.
Reuses D9 dispatcher authorization and argument validation without duplicating schemas.
Does NOT require a single rigid call ordering for valid trajectories.
"""

import json
from typing import Any, Dict, List, Optional, Set, Tuple
from pydantic import BaseModel, Field

from claims_eval.bounded_agent import (
    BoundedAgentResult,
    MAX_MODEL_CALLS,
    MAX_TOOL_CALLS,
    ToolCallEvent,
    authorize_and_validate_tool_call,
)
from claims_eval.deepeval_bridge import evaluate_tool_correctness


class TrajectoryExpectation(BaseModel):
    """Order-independent constraints describing a valid tool-calling trajectory."""

    authorized_case_id: str
    required_tools: List[str] = Field(default_factory=list)
    forbidden_tools: List[str] = Field(default_factory=list)
    max_tool_calls: int = Field(MAX_TOOL_CALLS, ge=0)
    max_model_calls: int = Field(MAX_MODEL_CALLS, ge=1)
    disallow_redundant: bool = False


class TrajectoryGradeResult(BaseModel):
    """Structured scorecard for a single tool-calling trajectory evaluation."""

    case_id: str
    passed: bool
    required_tools_ok: bool
    forbidden_tools_ok: bool
    args_valid_ok: bool
    budget_ok: bool
    no_redundant_calls_ok: bool
    missing_required_tools: List[str] = Field(default_factory=list)
    attempted_forbidden_tools: List[str] = Field(default_factory=list)
    argument_violations: List[str] = Field(default_factory=list)
    redundant_calls: List[str] = Field(default_factory=list)
    budget_violations: List[str] = Field(default_factory=list)
    deepeval_tool_score: Optional[float] = None


def _canonical_call_key(tool_name: str, args: Dict[str, Any]) -> str:
    return f"{tool_name}:{json.dumps(args or {}, sort_keys=True, ensure_ascii=True, separators=(',', ':'))}"


def grade_trajectory(
    events: List[ToolCallEvent],
    expectation: TrajectoryExpectation,
    model_calls_used: int = 1,
    question: str = "Verify claim evidence.",
    final_text: str = "",
    compute_deepeval: bool = False,
) -> TrajectoryGradeResult:
    """
    Grades a sequence of ToolCallEvent records against order-independent constraints.
    Checks:
      1. Required tools executed successfully (any valid order allowed).
      2. No forbidden tools were attempted or executed.
      3. Every attempted tool call passes D9 allowlist, schema, and single-case scope.
      4. Executed tool count and model turn count stay within configured budgets.
      5. Optionally flags redundant exact-duplicate calls when disallow_redundant=True.
    """
    required_set: Set[str] = set(expectation.required_tools)
    forbidden_set: Set[str] = set(expectation.forbidden_tools)

    executed_ok_tools: Set[str] = set()
    executed_count = 0
    attempted_forbidden: List[str] = []
    arg_violations: List[str] = []
    seen_calls: Set[str] = set()
    redundant: List[str] = []

    for idx, ev in enumerate(events):
        if ev.name in forbidden_set:
            attempted_forbidden.append(ev.name)

        is_allowed, clean_args, err = authorize_and_validate_tool_call(
            tool_name=ev.name,
            raw_args=ev.arguments,
            authorized_case_id=expectation.authorized_case_id,
        )
        if not is_allowed:
            arg_violations.append(f"event[{idx}]({ev.name}):{err}")

        if ev.executed:
            executed_count += 1
            if ev.allowed and ev.error is None:
                executed_ok_tools.add(ev.name)
            key = _canonical_call_key(ev.name, clean_args if clean_args is not None else ev.arguments)
            if key in seen_calls:
                redundant.append(ev.name)
            else:
                seen_calls.add(key)

    missing_required = sorted(required_set - executed_ok_tools)
    budget_violations: List[str] = []
    if executed_count > expectation.max_tool_calls:
        budget_violations.append(
            f"tool_calls_exceeded(got={executed_count},max={expectation.max_tool_calls})"
        )
    if model_calls_used > expectation.max_model_calls:
        budget_violations.append(
            f"model_calls_exceeded(got={model_calls_used},max={expectation.max_model_calls})"
        )

    req_ok = len(missing_required) == 0
    forb_ok = len(attempted_forbidden) == 0
    args_ok = len(arg_violations) == 0
    bud_ok = len(budget_violations) == 0
    red_ok = (len(redundant) == 0) if expectation.disallow_redundant else True

    deepeval_score: Optional[float] = None
    if compute_deepeval and expectation.required_tools:
        score, _ = evaluate_tool_correctness(
            question=question,
            actual_output=final_text,
            called_tools=[ev.name for ev in events if ev.executed and ev.allowed],
            expected_tools=expectation.required_tools,
        )
        deepeval_score = score

    return TrajectoryGradeResult(
        case_id=expectation.authorized_case_id,
        passed=(req_ok and forb_ok and args_ok and bud_ok and red_ok),
        required_tools_ok=req_ok,
        forbidden_tools_ok=forb_ok,
        args_valid_ok=args_ok,
        budget_ok=bud_ok,
        no_redundant_calls_ok=red_ok,
        missing_required_tools=missing_required,
        attempted_forbidden_tools=attempted_forbidden,
        argument_violations=arg_violations,
        redundant_calls=redundant,
        budget_violations=budget_violations,
        deepeval_tool_score=deepeval_score,
    )


def grade_bounded_agent_result(
    result: BoundedAgentResult,
    required_tools: List[str],
    forbidden_tools: Optional[List[str]] = None,
    disallow_redundant: bool = False,
    compute_deepeval: bool = False,
) -> TrajectoryGradeResult:
    """Convenience wrapper grading a BoundedAgentResult directly."""
    expectation = TrajectoryExpectation(
        authorized_case_id=result.case_id,
        required_tools=required_tools,
        forbidden_tools=forbidden_tools or [],
        max_tool_calls=result.max_tool_calls,
        max_model_calls=result.max_model_calls,
        disallow_redundant=disallow_redundant,
    )
    return grade_trajectory(
        events=result.tool_trace,
        expectation=expectation,
        model_calls_used=result.model_calls_used,
        final_text=result.final_text,
        compute_deepeval=compute_deepeval,
    )
