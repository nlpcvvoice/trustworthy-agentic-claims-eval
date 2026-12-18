"""
D5 Golden Dataset Evaluation Runner & Audit Persistence
Executes strictly split-isolated evaluation ('dev' in D5, frozen 'holdout' only in D6),
compares deterministic baseline vs controlled LangGraph workflow, computes stratified
Code Grader + DeepEval ToolCorrectness + optional GEval/RAGAS scores, and persists audit
logs to Snowflake AGENT_EVAL_RUN_LOGS and Langfuse.
"""

import argparse
import json
import os
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

from claims_eval.baseline import format_deterministic_summary, run_baseline_investigation
from claims_eval.deepeval_bridge import (
    evaluate_geval_adherence,
    evaluate_tool_correctness,
    route_trace_to_tools,
)
from claims_eval.graders import compute_stratified_metrics, grade_case_deterministic
from claims_eval.graph import run_agent_investigation
from claims_eval.model_client import (
    ModelSummarizationError,
    report_langfuse_scores,
    resolve_llm_credentials,
)
from claims_eval.repository import (
    ClaimRepository,
    LocalJsonClaimRepository,
    _resolve_snowflake_credentials,
)
from claims_eval.retrieval import PolicyRetriever
from claims_eval.schemas import ClaimEvidenceInput, ClaimEvidenceOutput, PolicyClause, SyntheticClaimRecord


class OverlayClaimRepository(ClaimRepository):
    """Wraps a base repository with optional inline golden fixture records or fault simulation."""

    def __init__(
        self,
        base_repo: ClaimRepository,
        overrides: Optional[Dict[str, SyntheticClaimRecord]] = None,
        raise_on_lookup: bool = False,
    ):
        self.base_repo = base_repo
        self.overrides = overrides or {}
        self.raise_on_lookup = raise_on_lookup

    def get_claim(self, case_id: str) -> Optional[SyntheticClaimRecord]:
        if self.raise_on_lookup:
            return None
        clean = case_id.strip().upper()
        if clean in self.overrides:
            return self.overrides[clean]
        return self.base_repo.get_claim(clean)

    def list_case_ids(self) -> List[str]:
        ids = set(self.base_repo.list_case_ids())
        ids.update(self.overrides.keys())
        return sorted(ids)


def _repo_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def default_dataset_path() -> str:
    return os.path.join(_repo_root(), "data", "golden_dataset", "cases.json")


def load_allowed_citation_ids(scenarios: List[Dict[str, Any]]) -> List[str]:
    clauses_path = os.path.join(_repo_root(), "data", "demo_policies", "clauses.json")
    allowed = set()
    if os.path.exists(clauses_path):
        with open(clauses_path, "r", encoding="utf-8") as f:
            for item in json.load(f):
                allowed.add(f"{item['document_id']}:{item['section_id']}")
    for sc in scenarios:
        for item in sc.get("policy_clauses_override") or []:
            allowed.add(f"{item['document_id']}:{item['section_id']}")
    return sorted(allowed)


def _make_fault_or_stub_summarizer(
    fault_injection: Optional[str],
    live_llm: bool,
) -> Optional[Callable[..., List[str]]]:
    if fault_injection == "timeout_summarizer":
        def _timeout_stub(*args, **kwargs):
            raise ModelSummarizationError("Simulated upstream LLM timeout.")
        return _timeout_stub

    if fault_injection == "schema_error_summarizer":
        def _schema_stub(*args, **kwargs):
            raise ModelSummarizationError("Simulated invalid JSON schema from LLM.")
        return _schema_stub

    if live_llm:
        return None

    def _offline_summarizer(facts, calculation, question, callbacks=None, retrieved_clauses=None):
        cit_part = (
            f" under [{retrieved_clauses[0]['citation_id']}]"
            if retrieved_clauses
            else ""
        )
        return [
            f"Verified claim {facts.get('case_id')} for peril {facts.get('peril')}{cit_part}.",
            f"Calculated illustrative net payout is {calculation['formatted_net_payout']}.",
        ]

    return _offline_summarizer


def log_eval_runs_to_snowflake(rows: List[Dict[str, Any]]) -> int:
    """Persists evaluation run records into Snowflake AGENT_EVAL_RUN_LOGS."""
    if not rows:
        return 0
    import snowflake.connector

    cfg, tok = _resolve_snowflake_credentials()
    if not cfg or not tok:
        raise RuntimeError("Snowflake credentials unavailable for AGENT_EVAL_RUN_LOGS writeback.")

    conn = snowflake.connector.connect(
        account=cfg["account"],
        user=cfg["user"],
        password=tok,
        role=cfg.get("role", "ACCOUNTADMIN"),
        warehouse=cfg.get("warehouse", os.environ.get("SNOWFLAKE_WAREHOUSE", "ENTERPRISE_AI_WH")),
        database=cfg.get("database", os.environ.get("SNOWFLAKE_DATABASE", "ENTERPRISE_AI_DB")),
        schema=cfg.get("schema", os.environ.get("SNOWFLAKE_SCHEMA", "CLAIMS_SCHEMA")),
    )
    cursor = conn.cursor()
    inserted = 0
    try:
        insert_sql = """
        INSERT INTO AGENT_EVAL_RUN_LOGS (
            EVAL_ID,
            RUN_TIMESTAMP,
            AGENT_MODEL,
            CLAIM_ID,
            TOOL_INVOKED,
            LATENCY_SECONDS,
            GROUND_TRUTH_FRAUD,
            AGENT_RECOMMENDATION,
            DECISION_MATCH,
            FAITHFULNESS_SCORE,
            AUDIT_PAYLOAD
        )
        SELECT %s, CURRENT_TIMESTAMP(), %s, %s, %s, %s, %s, %s, %s, %s, PARSE_JSON(%s)
        """
        for row in rows:
            cursor.execute(
                insert_sql,
                (
                    row["eval_id"],
                    row["agent_model"],
                    row["claim_id"],
                    row["tool_invoked"],
                    float(row["latency_seconds"]),
                    int(row.get("ground_truth_fraud", 0)),
                    row["agent_recommendation"],
                    bool(row["decision_match"]),
                    row.get("faithfulness_score"),
                    json.dumps(row["audit_payload"], ensure_ascii=True),
                ),
            )
            inserted += 1
        conn.commit()
    finally:
        cursor.close()
        conn.close()
    return inserted


def run_evaluation_suite(
    split: str = "dev",
    targets: Optional[List[str]] = None,
    dataset_path: Optional[str] = None,
    live_llm: bool = False,
    enable_langfuse: bool = False,
    write_snowflake: bool = False,
    run_geval: bool = False,
    allow_holdout_release: bool = False,
    preferred_provider: str = "or",
) -> Dict[str, Any]:
    """
    Runs golden evaluation suite on the requested split ('dev' by default).
    Enforces strict holdout lock unless allow_holdout_release=True is explicitly provided.
    """
    clean_split = split.strip().lower()
    if clean_split not in ("dev", "holdout"):
        raise ValueError(f"Unsupported split '{split}'. Expected 'dev' or 'holdout'.")
    if clean_split == "holdout" and not allow_holdout_release:
        raise ValueError(
            "Holdout split is locked during D5 development. Re-run in D6 with --allow-holdout-release."
        )

    active_targets = targets or ["baseline", "workflow"]
    ds_path = dataset_path or default_dataset_path()
    with open(ds_path, "r", encoding="utf-8") as f:
        all_scenarios: List[Dict[str, Any]] = json.load(f)

    scenarios = [item for item in all_scenarios if item["split"] == clean_split]
    allowed_citations = load_allowed_citation_ids(all_scenarios)
    base_repo = LocalJsonClaimRepository()

    model_label = "deterministic_baseline"
    if live_llm:
        try:
            _, _, model_label = resolve_llm_credentials(preferred=preferred_provider)
        except Exception:
            model_label = preferred_provider

    run_batch_id = f"eval-{clean_split}-{uuid.uuid4().hex[:8]}"
    report: Dict[str, Any] = {
        "batch_id": run_batch_id,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "split": clean_split,
        "scenario_count": len(scenarios),
        "live_llm": live_llm,
        "targets": {},
    }
    snowflake_rows: List[Dict[str, Any]] = []

    for target in active_targets:
        grade_results = []
        case_records = []

        for sc in scenarios:
            overrides: Dict[str, SyntheticClaimRecord] = {}
            if sc.get("claim_record"):
                rec = SyntheticClaimRecord(**sc["claim_record"])
                overrides[rec.case_id.strip().upper()] = rec

            fault = sc.get("fault_injection")
            repo = OverlayClaimRepository(
                base_repo=base_repo,
                overrides=overrides,
                raise_on_lookup=(fault == "unavailable_repo"),
            )
            retriever: Optional[PolicyRetriever] = None
            if sc.get("policy_clauses_override"):
                retriever = PolicyRetriever(
                    clauses=[PolicyClause(**c) for c in sc["policy_clauses_override"]]
                )

            inp = ClaimEvidenceInput(
                case_id=sc["lookup_case_id"],
                question=sc["question"],
            )
            t0 = time.perf_counter()
            if target == "baseline":
                output: ClaimEvidenceOutput = run_baseline_investigation(
                    inp,
                    repo=repo,
                    retriever=retriever,
                )
            elif target == "workflow":
                summarizer = _make_fault_or_stub_summarizer(fault, live_llm=live_llm)
                output = run_agent_investigation(
                    inp,
                    backend="local",
                    repo=repo,
                    retriever=retriever,
                    summarizer=summarizer,
                    preferred_provider=preferred_provider,
                    enable_langfuse=enable_langfuse,
                    trace_tags=[f"d5-{clean_split}", sc["category"], sc["case_id"]],
                )
            else:
                raise ValueError(f"Unsupported evaluation target '{target}'.")
            latency_s = round(time.perf_counter() - t0, 3)

            grade = grade_case_deterministic(output, sc, allowed_citations)
            grade_results.append(grade)

            called_tools = route_trace_to_tools(output.route_trace)
            tool_score, tool_ok = evaluate_tool_correctness(
                question=sc["question"],
                actual_output=" ".join(output.summary_statements),
                called_tools=called_tools,
                expected_tools=sc["expected_tools"],
            )

            geval_score: Optional[float] = None
            geval_passed: Optional[bool] = None
            geval_error: Optional[str] = None
            if (
                run_geval
                and live_llm
                and target == "workflow"
                and output.status.value == "COMPLETE"
                and fault is None
            ):
                ctx = [
                    f"Facts: {json.dumps(output.facts)}",
                    f"Payout: {output.calculation.model_dump_json() if output.calculation else 'None'}",
                    f"Citations: {json.dumps(output.citations)}",
                ]
                try:
                    gv = evaluate_geval_adherence(
                        question=sc["question"],
                        actual_output=" ".join(output.summary_statements),
                        context_items=ctx,
                        preferred_provider=preferred_provider,
                    )
                    geval_score = gv["score"]
                    geval_passed = gv["passed"]
                except Exception as exc:
                    geval_error = f"{type(exc).__name__}: {str(exc)[:180]}"

            if enable_langfuse and output.trace_id:
                score_payload: Dict[str, float] = {
                    "d5_deterministic_pass": 1.0 if grade.all_passed else 0.0,
                    "deepeval_tool_correctness": tool_score,
                }
                if geval_score is not None:
                    score_payload["deepeval_geval_adherence"] = geval_score
                report_langfuse_scores(
                    trace_id=output.trace_id,
                    scores=score_payload,
                    comment=f"D5 {clean_split} {sc['case_id']} ({sc['category']})",
                )

            if write_snowflake:
                snowflake_rows.append(
                    {
                        "eval_id": f"{run_batch_id}-{target[:2]}-{sc['case_id']}",
                        "agent_model": "baseline_code" if target == "baseline" else model_label,
                        "claim_id": f"{sc['case_id']}:{output.case_id}",
                        "tool_invoked": ",".join(called_tools) or "none",
                        "latency_seconds": latency_s,
                        "ground_truth_fraud": 0,
                        "agent_recommendation": output.status.value,
                        "decision_match": bool(grade.all_passed and tool_ok),
                        "faithfulness_score": geval_score,
                        "audit_payload": {
                            "split": clean_split,
                            "category": sc["category"],
                            "target": target,
                            "grade": grade.model_dump(),
                            "tool_correctness": tool_score,
                            "geval_passed": geval_passed,
                            "geval_error": geval_error,
                            "trace_id": output.trace_id,
                            "limitations": output.limitations,
                        },
                    }
                )

            case_records.append(
                {
                    "case_id": sc["case_id"],
                    "category": sc["category"],
                    "latency_seconds": latency_s,
                    "trace_id": output.trace_id,
                    "called_tools": called_tools,
                    "tool_correctness_score": tool_score,
                    "tool_correctness_passed": tool_ok,
                    "geval_score": geval_score,
                    "geval_passed": geval_passed,
                    "geval_error": geval_error,
                    "grade": grade.model_dump(),
                    "summary_statements": output.summary_statements,
                }
            )

        stratified = compute_stratified_metrics(grade_results)
        tool_pass_count = sum(1 for c in case_records if c["tool_correctness_passed"])
        report["targets"][target] = {
            "total_cases": len(case_records),
            "all_deterministic_passed": sum(1 for r in grade_results if r.all_passed),
            "tool_correctness_passed": tool_pass_count,
            "stratified_metrics": stratified,
            "cases": case_records,
        }

    if write_snowflake and snowflake_rows:
        report["snowflake_rows_written"] = log_eval_runs_to_snowflake(snowflake_rows)
    else:
        report["snowflake_rows_written"] = 0

    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run D5 Claims Evaluation Suite.")
    parser.add_argument("--split", default="dev", choices=["dev", "holdout"])
    parser.add_argument("--target", default="baseline,workflow", help="Comma-separated targets: baseline,workflow")
    parser.add_argument("--live-llm", action="store_true", help="Invoke real configured LLM for workflow")
    parser.add_argument("--langfuse", action="store_true", help="Enable Langfuse tracing & score writeback")
    parser.add_argument("--snowflake-log", action="store_true", help="Write audit rows to Snowflake AGENT_EVAL_RUN_LOGS")
    parser.add_argument("--geval", action="store_true", help="Run DeepEval GEval semantic judge on COMPLETE live cases")
    parser.add_argument("--allow-holdout-release", action="store_true", help="Unlock frozen holdout split (D6 only)")
    parser.add_argument("--output-json", default="", help="Optional path to save full JSON report")
    args = parser.parse_args()

    targets = [t.strip().lower() for t in args.target.split(",") if t.strip()]
    result = run_evaluation_suite(
        split=args.split,
        targets=targets,
        live_llm=args.live_llm,
        enable_langfuse=args.langfuse,
        write_snowflake=args.snowflake_log,
        run_geval=args.geval,
        allow_holdout_release=args.allow_holdout_release,
    )

    if args.output_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=True)

    summary = {
        "batch_id": result["batch_id"],
        "split": result["split"],
        "scenario_count": result["scenario_count"],
        "snowflake_rows_written": result["snowflake_rows_written"],
        "targets": {
            k: {
                "total_cases": v["total_cases"],
                "all_deterministic_passed": v["all_deterministic_passed"],
                "tool_correctness_passed": v["tool_correctness_passed"],
                "stratified_metrics": v["stratified_metrics"],
            }
            for k, v in result["targets"].items()
        },
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
