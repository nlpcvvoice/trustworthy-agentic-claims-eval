"""
D5 Golden Dataset Evaluation Runner & Audit Persistence
Executes strictly split-isolated evaluation ('dev' in D5, frozen 'holdout' only in D6),
compares deterministic baseline vs controlled LangGraph workflow, computes stratified
Code Grader + DeepEval ToolCorrectness + optional GEval/RAGAS scores, and persists audit
logs to Snowflake AGENT_EVAL_RUN_LOGS and Langfuse.
"""

import argparse
import hashlib
import json
import os
import subprocess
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
    get_default_repository,
)
from claims_eval.retrieval import PolicyRetriever, get_default_retriever
from claims_eval.schemas import ClaimEvidenceInput, ClaimEvidenceOutput, PolicyClause, SyntheticClaimRecord


class OverlayClaimRepository(ClaimRepository):
    """Wraps a primary repository with optional inline fixtures, fallback registry, or fault simulation."""

    def __init__(
        self,
        base_repo: ClaimRepository,
        overrides: Optional[Dict[str, SyntheticClaimRecord]] = None,
        fallback_repo: Optional[ClaimRepository] = None,
        raise_on_lookup: bool = False,
    ):
        self.base_repo = base_repo
        self.overrides = overrides or {}
        self.fallback_repo = fallback_repo
        self.raise_on_lookup = raise_on_lookup

    def get_claim(self, case_id: str) -> Optional[SyntheticClaimRecord]:
        if self.raise_on_lookup:
            return None
        clean = case_id.strip().upper()
        if clean in self.overrides:
            return self.overrides[clean]
        rec = self.base_repo.get_claim(clean)
        if rec is None and self.fallback_repo is not None:
            return self.fallback_repo.get_claim(clean)
        return rec

    def list_case_ids(self) -> List[str]:
        ids = set(self.base_repo.list_case_ids())
        ids.update(self.overrides.keys())
        if self.fallback_repo is not None:
            ids.update(self.fallback_repo.list_case_ids())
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


def _sha256_files(paths: List[str]) -> str:
    digest = hashlib.sha256()
    for p in paths:
        digest.update(os.path.basename(p).encode("utf-8"))
        if os.path.exists(p):
            with open(p, "rb") as f:
                digest.update(f.read())
    return digest.hexdigest()


def compute_release_provenance(dataset_path: str) -> Dict[str, str]:
    """Computes frozen provenance hashes required for D6 release discipline."""
    root = _repo_root()
    try:
        git_commit = (
            subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
            .decode("utf-8")
            .strip()
        )
    except Exception:
        git_commit = "unknown"

    lock_hash = _sha256_files([
        os.path.join(root, "pyproject.toml"),
        os.path.join(root, "docs", "sdk_versions.md"),
    ])
    dataset_hash = _sha256_files([dataset_path])
    prompt_hash = _sha256_files([
        os.path.join(root, "src", "claims_eval", "model_client.py"),
        os.path.join(root, "src", "claims_eval", "deepeval_bridge.py"),
    ])
    return {
        "git_commit": git_commit,
        "lock_hash": lock_hash,
        "dataset_hash": dataset_hash,
        "prompt_hash": prompt_hash,
    }


def write_append_only_json(path: str, payload: Dict[str, Any]) -> str:
    """Writes JSON report atomically without overwriting existing release artifacts."""
    abs_path = os.path.abspath(path)
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)
    with open(abs_path, "x", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=True)
    return abs_path


def run_snowflake_live_audit_probe(
    case_id: str = "CLM-FRAUD-0001",
    preferred_provider: str = "or",
    enable_langfuse: bool = True,
) -> Dict[str, Any]:
    """Executes one live Snowflake claim + Snowflake POLICY_CLAUSES + LLM + Langfuse audit probe."""
    t0 = time.perf_counter()
    out = run_agent_investigation(
        ClaimEvidenceInput(
            case_id=case_id,
            question="Verify claim evidence, applicable policy clause, and illustrative payout cap.",
        ),
        backend="snowflake",
        use_mcp=True,
        preferred_provider=preferred_provider,
        enable_langfuse=enable_langfuse,
        trace_tags=["d6-snowflake-live-probe", "snowflake", preferred_provider],
    )
    latency_s = round(time.perf_counter() - t0, 3)
    fallback_triggered = any("fallback" in item.lower() for item in out.limitations)
    return {
        "case_id": out.case_id,
        "status": out.status.value,
        "net_payout_cents": out.calculation.net_payout_cents if out.calculation else None,
        "citations": out.citations,
        "trace_id": out.trace_id,
        "latency_seconds": latency_s,
        "fallback_triggered": fallback_triggered,
        "summary_statements": out.summary_statements,
    }


def run_evaluation_suite(
    split: str = "dev",
    targets: Optional[List[str]] = None,
    dataset_path: Optional[str] = None,
    backend: str = "local",
    live_llm: bool = False,
    enable_langfuse: bool = False,
    write_snowflake: bool = False,
    run_geval: bool = False,
    allow_holdout_release: bool = False,
    release_tag: Optional[str] = None,
    run_kind: Optional[str] = None,
    include_snowflake_probe: bool = False,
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

    clean_backend = backend.strip().lower()
    if clean_backend not in ("local", "snowflake"):
        raise ValueError(f"Unsupported eval backend '{backend}'. Expected 'local' or 'snowflake'.")

    active_targets = targets or ["baseline", "workflow"]
    ds_path = dataset_path or default_dataset_path()
    with open(ds_path, "r", encoding="utf-8") as f:
        all_scenarios: List[Dict[str, Any]] = json.load(f)

    scenarios = [item for item in all_scenarios if item["split"] == clean_split]
    allowed_citations = load_allowed_citation_ids(all_scenarios)
    base_repo: ClaimRepository = (
        get_default_repository("snowflake") if clean_backend == "snowflake" else LocalJsonClaimRepository()
    )
    local_fixture_fallback: Optional[ClaimRepository] = (
        LocalJsonClaimRepository() if clean_backend == "snowflake" else None
    )
    default_retriever: Optional[PolicyRetriever] = (
        get_default_retriever("snowflake") if clean_backend == "snowflake" else None
    )

    model_label = "deterministic_baseline"
    if live_llm:
        try:
            _, _, model_label = resolve_llm_credentials(preferred=preferred_provider)
        except Exception:
            model_label = preferred_provider

    run_batch_id = f"eval-{clean_split}-{uuid.uuid4().hex[:8]}"
    provenance = compute_release_provenance(ds_path)
    report: Dict[str, Any] = {
        "batch_id": run_batch_id,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "split": clean_split,
        "run_kind": run_kind or clean_split,
        "release_tag": release_tag or "untagged",
        "backend": clean_backend,
        "scenario_count": len(scenarios),
        "live_llm": live_llm,
        "model_label": model_label,
        "provenance": provenance,
        "targets": {},
    }
    snowflake_rows: List[Dict[str, Any]] = []

    try:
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
                    fallback_repo=local_fixture_fallback,
                    raise_on_lookup=(fault == "unavailable_repo"),
                )
                retriever: Optional[PolicyRetriever] = default_retriever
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
                        backend=clean_backend,
                        repo=repo,
                        retriever=retriever,
                        summarizer=summarizer,
                        preferred_provider=preferred_provider,
                        enable_langfuse=enable_langfuse,
                        trace_tags=[
                            f"d6-{clean_split}",
                            report["release_tag"],
                            sc["category"],
                            sc["case_id"],
                        ],
                    )
                else:
                    raise ValueError(f"Unsupported evaluation target '{target}'.")
                latency_s = round(time.perf_counter() - t0, 3)

                fallback_triggered = any("fallback" in item.lower() for item in output.limitations)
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
                geval_reason: Optional[str] = None
                geval_error: Optional[str] = None
                if (
                    run_geval
                    and live_llm
                    and target == "workflow"
                    and output.status.value == "COMPLETE"
                    and fault is None
                ):
                    policy_ctx = [
                        f"[{c.get('citation_id')}] ({c.get('version', '')}, {c.get('jurisdiction', '')}) {c.get('title', '')}: {c.get('text', '')}"
                        for c in (output.retrieved_clauses or [])
                    ]
                    ctx = [
                        f"Facts: {json.dumps(output.facts)}",
                        f"Payout: {output.calculation.model_dump_json() if output.calculation else 'None'}",
                        *(policy_ctx or [f"Citations: {json.dumps(output.citations)}"]),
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
                        geval_reason = gv["reason"]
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
                        comment=f"{report['release_tag']} {clean_split} {sc['case_id']} ({sc['category']})",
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
                                "release_tag": report["release_tag"],
                                "run_kind": report["run_kind"],
                                "backend": clean_backend,
                                "split": clean_split,
                                "category": sc["category"],
                                "target": target,
                                "grade": grade.model_dump(),
                                "tool_correctness": tool_score,
                                "geval_passed": geval_passed,
                                "geval_error": geval_error,
                                "fallback_triggered": fallback_triggered,
                                "trace_id": output.trace_id,
                                "provenance": provenance,
                                "limitations": output.limitations,
                            },
                        }
                    )

                case_records.append(
                    {
                        "case_id": sc["case_id"],
                        "category": sc["category"],
                        "fault_injection": fault,
                        "latency_seconds": latency_s,
                        "fallback_triggered": fallback_triggered,
                        "trace_id": output.trace_id,
                        "called_tools": called_tools,
                        "tool_correctness_score": tool_score,
                        "tool_correctness_passed": tool_ok,
                        "geval_score": geval_score,
                        "geval_passed": geval_passed,
                        "geval_reason": geval_reason,
                        "geval_error": geval_error,
                        "grade": grade.model_dump(),
                        "summary_statements": output.summary_statements,
                        "limitations": output.limitations,
                        "human_review": {
                            "supported_by_evidence": None,
                            "overreach_violation": None,
                            "status": "pending_manual_review",
                        },
                    }
                )

            stratified = compute_stratified_metrics(grade_results)
            tool_pass_count = sum(1 for c in case_records if c["tool_correctness_passed"])
            geval_scores = [c["geval_score"] for c in case_records if c["geval_score"] is not None]
            report["targets"][target] = {
                "total_cases": len(case_records),
                "all_deterministic_passed": sum(1 for r in grade_results if r.all_passed),
                "tool_correctness_passed": tool_pass_count,
                "fallback_count": sum(1 for c in case_records if c["fallback_triggered"]),
                "avg_latency_seconds": round(
                    sum(c["latency_seconds"] for c in case_records) / max(len(case_records), 1), 3
                ),
                "geval_scored_count": len(geval_scores),
                "geval_avg_score": round(sum(geval_scores) / len(geval_scores), 4) if geval_scores else None,
                "stratified_metrics": stratified,
                "cases": case_records,
            }
    finally:
        if hasattr(base_repo, "close"):
            base_repo.close()

    if include_snowflake_probe:
        report["snowflake_live_probe"] = run_snowflake_live_audit_probe(
            preferred_provider=preferred_provider,
            enable_langfuse=enable_langfuse,
        )

    if write_snowflake and snowflake_rows:
        report["snowflake_rows_written"] = log_eval_runs_to_snowflake(snowflake_rows)
    else:
        report["snowflake_rows_written"] = 0

    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run D5/D6 Claims Evaluation Suite.")
    parser.add_argument("--split", default="dev", choices=["dev", "holdout"])
    parser.add_argument("--target", default="baseline,workflow", help="Comma-separated targets: baseline,workflow")
    parser.add_argument("--backend", default="local", choices=["local", "snowflake"])
    parser.add_argument("--live-llm", action="store_true", help="Invoke real configured LLM for workflow")
    parser.add_argument("--langfuse", action="store_true", help="Enable Langfuse tracing & score writeback")
    parser.add_argument("--snowflake-log", action="store_true", help="Write audit rows to Snowflake AGENT_EVAL_RUN_LOGS")
    parser.add_argument("--snowflake-probe", action="store_true", help="Run live CLM-FRAUD-0001 Snowflake+MCP+LLM probe")
    parser.add_argument("--geval", action="store_true", help="Run DeepEval GEval semantic judge on COMPLETE live cases")
    parser.add_argument("--allow-holdout-release", action="store_true", help="Unlock frozen holdout split (D6 only)")
    parser.add_argument("--release", default="", help="Immutable release tag enabling append-only output")
    parser.add_argument("--run-kind", default="", choices=["", "dev", "holdout", "regression"])
    parser.add_argument("--output-json", default="", help="Optional path to save full JSON report")
    args = parser.parse_args()

    targets = [t.strip().lower() for t in args.target.split(",") if t.strip()]
    result = run_evaluation_suite(
        split=args.split,
        targets=targets,
        backend=args.backend,
        live_llm=args.live_llm,
        enable_langfuse=args.langfuse,
        write_snowflake=args.snowflake_log,
        run_geval=args.geval,
        allow_holdout_release=args.allow_holdout_release,
        release_tag=args.release or None,
        run_kind=args.run_kind or None,
        include_snowflake_probe=args.snowflake_probe,
    )

    if args.output_json:
        if args.release:
            write_append_only_json(args.output_json, result)
        else:
            os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
            with open(args.output_json, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2, ensure_ascii=True)
    elif args.release:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out_path = os.path.join(
            _repo_root(),
            "reports",
            f"eval_{result['split']}_{args.release}_{ts}.json",
        )
        write_append_only_json(out_path, result)
        result["saved_artifact"] = out_path

    summary = {
        "batch_id": result["batch_id"],
        "split": result["split"],
        "run_kind": result["run_kind"],
        "release_tag": result["release_tag"],
        "backend": result["backend"],
        "scenario_count": result["scenario_count"],
        "snowflake_rows_written": result["snowflake_rows_written"],
        "provenance": result["provenance"],
        "targets": {
            k: {
                "total_cases": v["total_cases"],
                "all_deterministic_passed": v["all_deterministic_passed"],
                "tool_correctness_passed": v["tool_correctness_passed"],
                "fallback_count": v["fallback_count"],
                "avg_latency_seconds": v["avg_latency_seconds"],
                "geval_scored_count": v["geval_scored_count"],
                "geval_avg_score": v["geval_avg_score"],
                "stratified_metrics": v["stratified_metrics"],
            }
            for k, v in result["targets"].items()
        },
        "snowflake_live_probe": result.get("snowflake_live_probe"),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
