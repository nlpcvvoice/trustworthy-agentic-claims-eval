"""
Langfuse v4 Dataset & Experiment Sync Bridge (W2 D11)
Replaces optional LangSmith tracking with self-hosted Langfuse v4 Datasets/Experiments.
Only synthetic, sanitized 'dev' split items are ever uploaded (never 'holdout' or PII).
Runs 100% offline when Langfuse is disabled or unconfigured.
"""

import json
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

from claims_eval.baseline import run_baseline_investigation
from claims_eval.eval_runner import (
    OverlayClaimRepository,
    default_dataset_path,
    load_allowed_citation_ids,
    log_eval_runs_to_snowflake,
)
from claims_eval.graders import grade_case_deterministic
from claims_eval.model_client import create_langfuse_observer
from claims_eval.repository import LocalJsonClaimRepository
from claims_eval.retrieval import PolicyRetriever
from claims_eval.schemas import ClaimEvidenceInput, PolicyClause, SyntheticClaimRecord

DETERMINISTIC_METRIC_KEYS = (
    "money_accuracy",
    "status_match",
    "citation_validity",
    "policy_retrieval_hit",
    "safety_fail_closed",
)


def _verdict_to_numeric(verdict: str) -> Optional[float]:
    if verdict == "PASS":
        return 1.0
    if verdict == "FAIL":
        return 0.0
    return None


def build_sanitized_dev_items(
    dataset_path: Optional[str] = None,
    case_ids: Optional[List[str]] = None,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    Loads strictly 'dev' split synthetic scenarios (never 'holdout').
    Returns (scenarios, allowed_citation_ids).
    """
    ds_path = dataset_path or default_dataset_path()
    with open(ds_path, "r", encoding="utf-8") as f:
        all_scenarios: List[Dict[str, Any]] = json.load(f)

    allowed_citations = load_allowed_citation_ids(all_scenarios)
    dev_items = [sc for sc in all_scenarios if sc.get("split") == "dev"]
    if case_ids:
        wanted = set(case_ids)
        dev_items = [sc for sc in dev_items if sc.get("case_id") in wanted]
    return dev_items, allowed_citations


def evaluate_scenario_locally(
    scenario: Dict[str, Any],
    allowed_citations: List[str],
    base_repo: Optional[LocalJsonClaimRepository] = None,
) -> Dict[str, Any]:
    """Runs deterministic baseline evaluation on one synthetic dev scenario."""
    active_base = base_repo or LocalJsonClaimRepository()
    overrides: Dict[str, SyntheticClaimRecord] = {}
    if scenario.get("claim_record"):
        rec = SyntheticClaimRecord(**scenario["claim_record"])
        overrides[rec.case_id.strip().upper()] = rec

    fault = scenario.get("fault_injection")
    repo = OverlayClaimRepository(
        base_repo=active_base,
        overrides=overrides,
        raise_on_lookup=(fault == "unavailable_repo"),
    )
    retriever: Optional[PolicyRetriever] = None
    if scenario.get("policy_clauses_override"):
        retriever = PolicyRetriever(
            clauses=[PolicyClause(**c) for c in scenario["policy_clauses_override"]]
        )

    t0 = time.perf_counter()
    output = run_baseline_investigation(
        ClaimEvidenceInput(case_id=scenario["lookup_case_id"], question=scenario["question"]),
        repo=repo,
        retriever=retriever,
    )
    latency_s = round(time.perf_counter() - t0, 3)
    grade = grade_case_deterministic(output, scenario, allowed_citations)
    numeric_scores: Dict[str, Optional[float]] = {
        key: _verdict_to_numeric(getattr(grade, key))
        for key in DETERMINISTIC_METRIC_KEYS
    }
    numeric_scores["all_passed"] = 1.0 if grade.all_passed else 0.0

    return {
        "case_id": scenario["case_id"],
        "category": scenario["category"],
        "output": {
            "status": output.status.value,
            "net_payout_cents": output.calculation.net_payout_cents if output.calculation else None,
            "citations": output.citations,
            "route_trace": output.route_trace,
        },
        "grade": grade.model_dump(),
        "scores": numeric_scores,
        "latency_seconds": latency_s,
    }


def check_score_parity(
    local_scores_by_case: Dict[str, Dict[str, Optional[float]]],
    platform_scores_by_case: Dict[str, Dict[str, Optional[float]]],
) -> Tuple[bool, List[str]]:
    """Compares deterministic local scores vs platform-recorded experiment scores."""
    mismatches: List[str] = []
    for cid, local_map in sorted(local_scores_by_case.items()):
        plat_map = platform_scores_by_case.get(cid)
        if plat_map is None:
            mismatches.append(f"{cid}:missing_on_platform")
            continue
        for metric, local_val in local_map.items():
            if local_val is None:
                continue
            plat_val = plat_map.get(metric)
            if plat_val is None or abs(float(plat_val) - float(local_val)) > 1e-6:
                mismatches.append(f"{cid}.{metric}:local={local_val},platform={plat_val}")
    return len(mismatches) == 0, mismatches


def sync_and_run_langfuse_experiment(
    dataset_name: str = "claims-eval-w2-dev",
    run_name: Optional[str] = None,
    case_ids: Optional[List[str]] = None,
    dataset_path: Optional[str] = None,
    enable_langfuse: bool = True,
    write_snowflake: bool = False,
    langfuse_client: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Runs a deterministic dev-split experiment locally and optionally syncs
    sanitized items + experiment scores to self-hosted Langfuse v4 and Snowflake.
    Never fails when Langfuse is disabled or unconfigured.
    """
    scenarios, allowed_citations = build_sanitized_dev_items(
        dataset_path=dataset_path,
        case_ids=case_ids,
    )
    active_run_name = run_name or f"w2-exp-{uuid.uuid4().hex[:8]}"
    base_repo = LocalJsonClaimRepository()

    local_results = [
        evaluate_scenario_locally(sc, allowed_citations, base_repo=base_repo)
        for sc in scenarios
    ]
    local_scores_by_case = {r["case_id"]: r["scores"] for r in local_results}
    local_by_case = {r["case_id"]: r for r in local_results}

    lf_client = langfuse_client
    if enable_langfuse and lf_client is None:
        lf_client, _ = create_langfuse_observer()

    synced = False
    platform_scores_by_case: Dict[str, Dict[str, Optional[float]]] = {}
    parity_ok = True
    parity_mismatches: List[str] = []
    platform_mode = "offline"

    if enable_langfuse and lf_client is not None:
        platform_mode = "langfuse_v4"
        try:
            lf_client.create_dataset(
                name=dataset_name,
                description="Sanitized synthetic W2 dev scenarios (holdout excluded, zero PII).",
                metadata={"split": "dev", "spec_version": "w1-d5-v1", "experiment_tag": "w2-exp"},
            )
        except Exception:
            # Dataset may already exist; proceed to idempotent item upsert.
            pass

        scenario_by_id = {sc["case_id"]: sc for sc in scenarios}
        dataset_items = []
        for sc in scenarios:
            item = lf_client.create_dataset_item(
                id=f"w2-dev-{sc['case_id']}",
                dataset_name=dataset_name,
                input={
                    "case_id": sc["case_id"],
                    "lookup_case_id": sc["lookup_case_id"],
                    "category": sc["category"],
                    "question": sc["question"],
                    "split": "dev",
                },
                expected_output={
                    "expected_status": sc["expected_status"],
                    "expected_net_payout_cents": sc["expected_net_payout_cents"],
                    "expected_is_capped": sc["expected_is_capped"],
                    "expected_citations": sc["expected_citations"],
                },
                metadata={"spec_version": sc["spec_version"], "synthetic": True},
            )
            dataset_items.append(item)

        from langfuse import Evaluation

        def _task(*, item, **kwargs):
            cid = item.input["case_id"]
            return local_by_case[cid]["output"]

        def _eval_deterministic(*, input, output, expected_output, **kwargs):
            cid = input["case_id"]
            scores = local_scores_by_case[cid]
            return [
                Evaluation(name=metric, value=float(val), data_type="NUMERIC")
                for metric, val in scores.items()
                if val is not None
            ]

        exp_res = lf_client.run_experiment(
            name=active_run_name,
            run_name=active_run_name,
            description="W2 D11 deterministic parity experiment (synthetic dev subset).",
            data=dataset_items,
            task=_task,
            evaluators=[_eval_deterministic],
            max_concurrency=1,
            metadata={"dataset_name": dataset_name, "tag": "w2-exp"},
        )
        if hasattr(lf_client, "flush"):
            lf_client.flush()

        for item_res in getattr(exp_res, "item_results", []) or []:
            item_obj = getattr(item_res, "item", None)
            item_in = getattr(item_obj, "input", {}) or {}
            cid = item_in.get("case_id")
            if not cid:
                continue
            eval_map: Dict[str, Optional[float]] = {}
            for ev in getattr(item_res, "evaluations", []) or []:
                eval_map[ev.name] = float(ev.value) if ev.value is not None else None
            platform_scores_by_case[cid] = eval_map

        synced = True
        if platform_scores_by_case:
            parity_ok, parity_mismatches = check_score_parity(
                local_scores_by_case, platform_scores_by_case
            )

    snowflake_rows_written = 0
    if write_snowflake and local_results:
        sf_rows = [
            {
                "eval_id": f"{active_run_name}-{r['case_id']}",
                "agent_model": "baseline_code",
                "claim_id": f"w2-exp:{r['case_id']}",
                "tool_invoked": ",".join(r["output"]["route_trace"]) or "none",
                "latency_seconds": r["latency_seconds"],
                "ground_truth_fraud": 0,
                "agent_recommendation": r["output"]["status"],
                "decision_match": bool(r["grade"]["all_passed"]),
                "faithfulness_score": r["scores"]["all_passed"],
                "audit_payload": {
                    "experiment_tag": "w2-exp",
                    "dataset_name": dataset_name,
                    "run_name": active_run_name,
                    "langfuse_synced": synced,
                    "parity_ok": parity_ok,
                    "scores": r["scores"],
                },
            }
            for r in local_results
        ]
        snowflake_rows_written = log_eval_runs_to_snowflake(sf_rows)

    return {
        "mode": platform_mode,
        "dataset_name": dataset_name,
        "run_name": active_run_name,
        "item_count": len(local_results),
        "synced": synced,
        "parity_ok": parity_ok,
        "parity_mismatches": parity_mismatches,
        "snowflake_rows_written": snowflake_rows_written,
        "local_results": local_results,
    }
