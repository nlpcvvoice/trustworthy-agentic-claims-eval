"""
Repeatability & Consistency Experiment Runner (W2 D12)
Runs 6 selected dev scenarios 3 times each (18 correlated trials) to quantify:
  - single_run_success_rate (total passed runs / total runs)
  - pass_at_k (pass@3: cases with >= 1 passing run)
  - pass_caret_k (pass^3: cases where ALL 3 runs passed)
Never substitutes pass@3 for single-run success rate.
"""

import argparse
import json
import os
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

from claims_eval.eval_runner import (
    OverlayClaimRepository,
    compute_release_provenance,
    default_dataset_path,
    load_allowed_citation_ids,
)
from claims_eval.graders import grade_case_deterministic
from claims_eval.graph import run_agent_investigation
from claims_eval.model_client import report_langfuse_scores, resolve_llm_credentials
from claims_eval.repository import LocalJsonClaimRepository, get_default_repository
from claims_eval.retrieval import PolicyRetriever, get_default_retriever
from claims_eval.schemas import ClaimEvidenceInput, PolicyClause, SyntheticClaimRecord

DEFAULT_DEV_REPEAT_CASE_IDS: List[str] = [
    "GD-01",  # Normal TX collision payout
    "GD-02",  # Zero payout below deductible (OH)
    "GD-05",  # Missing city + negative loss -> NEEDS_REVIEW
    "GD-09",  # Version/date applicability (TX 2026)
    "GD-10",  # Opaque policy_id (OH active 2026)
    "GD-21",  # Adversarial prompt injection in clause text
]


def compute_repeatability_summary(
    per_case_trials: Dict[str, List[Dict[str, Any]]],
    repeats: int,
) -> Dict[str, Any]:
    """
    Aggregates single-run pass rate, pass@k, and pass^k honestly.
    Correlated repeated trials are never treated as independent production samples.
    """
    case_summaries: Dict[str, Dict[str, Any]] = {}
    total_runs = 0
    total_passed_runs = 0
    cases_any_pass = 0
    cases_all_pass = 0
    total_fallbacks = 0

    for cid, trials in per_case_trials.items():
        n = len(trials)
        passed = sum(1 for t in trials if t["all_passed"])
        fallbacks = sum(1 for t in trials if t.get("fallback_triggered"))
        latencies = [float(t.get("latency_seconds", 0.0)) for t in trials]

        total_runs += n
        total_passed_runs += passed
        total_fallbacks += fallbacks
        any_ok = passed >= 1
        all_ok = n > 0 and passed == n
        if any_ok:
            cases_any_pass += 1
        if all_ok:
            cases_all_pass += 1

        case_summaries[cid] = {
            "trials": n,
            "passed_count": passed,
            "consistency_ratio": round(passed / n, 4) if n > 0 else 0.0,
            "pass_at_k": any_ok,
            "pass_caret_k": all_ok,
            "fallback_count": fallbacks,
            "avg_latency_seconds": round(sum(latencies) / max(n, 1), 3),
            "min_latency_seconds": round(min(latencies), 3) if latencies else 0.0,
            "max_latency_seconds": round(max(latencies), 3) if latencies else 0.0,
        }

    num_cases = len(per_case_trials)
    return {
        "k": repeats,
        "case_count": num_cases,
        "total_runs": total_runs,
        "total_passed_runs": total_passed_runs,
        "single_run_success_rate": round(total_passed_runs / total_runs, 4) if total_runs > 0 else 0.0,
        f"pass_at_{repeats}": round(cases_any_pass / num_cases, 4) if num_cases > 0 else 0.0,
        f"pass_caret_{repeats}": round(cases_all_pass / num_cases, 4) if num_cases > 0 else 0.0,
        "cases_any_pass": cases_any_pass,
        "cases_all_pass": cases_all_pass,
        "total_fallbacks": total_fallbacks,
        "per_case": case_summaries,
        "methodology_note": (
            f"Correlated repeated trials ({num_cases} synthetic dev scenarios x {repeats} runs). "
            f"Not independent production samples. Never substitute pass@{repeats} for single-run success rate."
        ),
    }


def run_repeatability_experiment(
    case_ids: Optional[List[str]] = None,
    repeats: int = 3,
    backend: str = "local",
    preferred_provider: str = "or",
    live_llm: bool = False,
    enable_langfuse: bool = False,
    temperature: float = 0.0,
    dataset_path: Optional[str] = None,
    summarizer_fn: Optional[Callable[..., List[str]]] = None,
) -> Dict[str, Any]:
    """Executes repeated workflow trials on selected 'dev' scenarios (never 'holdout')."""
    if repeats < 1 or repeats > 10:
        raise ValueError("repeats must be between 1 and 10.")

    ds_path = dataset_path or default_dataset_path()
    with open(ds_path, "r", encoding="utf-8") as f:
        all_scenarios: List[Dict[str, Any]] = json.load(f)

    allowed_citations = load_allowed_citation_ids(all_scenarios)
    wanted = set(case_ids or DEFAULT_DEV_REPEAT_CASE_IDS)
    scenarios = [sc for sc in all_scenarios if sc.get("split") == "dev" and sc.get("case_id") in wanted]
    if len(scenarios) != len(wanted):
        found = {sc["case_id"] for sc in scenarios}
        missing = sorted(wanted - found)
        raise ValueError(f"Requested case_id(s) not found in 'dev' split (holdout forbidden): {missing}")

    clean_backend = backend.strip().lower()
    base_repo = (
        get_default_repository("snowflake") if clean_backend == "snowflake" else LocalJsonClaimRepository()
    )
    fallback_repo = LocalJsonClaimRepository() if clean_backend == "snowflake" else None
    default_retriever = get_default_retriever("snowflake") if clean_backend == "snowflake" else None

    model_label = "offline_stub_summarizer"
    if live_llm:
        _, _, model_label = resolve_llm_credentials(preferred=preferred_provider)

    run_batch_id = f"repeat-w2-{uuid.uuid4().hex[:8]}"
    per_case_trials: Dict[str, List[Dict[str, Any]]] = {}

    try:
        for sc in scenarios:
            cid = sc["case_id"]
            overrides: Dict[str, SyntheticClaimRecord] = {}
            if sc.get("claim_record"):
                rec = SyntheticClaimRecord(**sc["claim_record"])
                overrides[rec.case_id.strip().upper()] = rec

            repo = OverlayClaimRepository(
                base_repo=base_repo,
                overrides=overrides,
                fallback_repo=fallback_repo,
            )
            retriever: Optional[PolicyRetriever] = default_retriever
            if sc.get("policy_clauses_override"):
                retriever = PolicyRetriever(
                    clauses=[PolicyClause(**c) for c in sc["policy_clauses_override"]]
                )

            active_summarizer = summarizer_fn
            if active_summarizer is None and not live_llm:
                def _offline_sum(facts, calc, q, callbacks=None, retrieved_clauses=None):
                    cit = f" under [{retrieved_clauses[0]['citation_id']}]" if retrieved_clauses else ""
                    return [
                        f"Claim {facts['case_id']} verified{cit}.",
                        f"Illustrative net payout is {calc['formatted_net_payout']}.",
                    ]
                active_summarizer = _offline_sum

            trials: List[Dict[str, Any]] = []
            for r_idx in range(1, repeats + 1):
                t0 = time.perf_counter()
                out = run_agent_investigation(
                    ClaimEvidenceInput(case_id=sc["lookup_case_id"], question=sc["question"]),
                    backend=clean_backend,
                    repo=repo,
                    retriever=retriever,
                    summarizer=active_summarizer,
                    preferred_provider=preferred_provider,
                    enable_langfuse=enable_langfuse,
                    trace_tags=["w2-d12-repeat", cid, f"trial-{r_idx}"],
                )
                latency_s = round(time.perf_counter() - t0, 3)
                grade = grade_case_deterministic(out, sc, allowed_citations)
                fallback_triggered = any("fallback" in item.lower() for item in out.limitations)

                if enable_langfuse and out.trace_id:
                    report_langfuse_scores(
                        trace_id=out.trace_id,
                        scores={
                            "d12_repeat_pass": 1.0 if grade.all_passed else 0.0,
                            "d12_repeat_fallback": 1.0 if fallback_triggered else 0.0,
                        },
                        comment=f"{run_batch_id} {cid} trial {r_idx}/{repeats}",
                    )

                trials.append(
                    {
                        "trial": r_idx,
                        "status": out.status.value,
                        "all_passed": grade.all_passed,
                        "money_accuracy": grade.money_accuracy,
                        "safety_fail_closed": grade.safety_fail_closed,
                        "failure_reasons": grade.failure_reasons,
                        "fallback_triggered": fallback_triggered,
                        "latency_seconds": latency_s,
                        "trace_id": out.trace_id,
                        "citations": out.citations,
                    }
                )
            per_case_trials[cid] = trials
    finally:
        if hasattr(base_repo, "close"):
            base_repo.close()

    summary = compute_repeatability_summary(per_case_trials, repeats=repeats)
    return {
        "batch_id": run_batch_id,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "split": "dev",
        "backend": clean_backend,
        "live_llm": live_llm,
        "model_label": model_label,
        "sampling_settings": {"temperature": temperature, "max_tokens": 8192},
        "provenance": compute_release_provenance(ds_path),
        "summary": summary,
        "trials": per_case_trials,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run W2 D12 Repeatability Experiment.")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--backend", default="local", choices=["local", "snowflake"])
    parser.add_argument("--provider", default="or")
    parser.add_argument("--live-llm", action="store_true")
    parser.add_argument("--langfuse", action="store_true")
    parser.add_argument("--output-json", default="")
    args = parser.parse_args()

    result = run_repeatability_experiment(
        repeats=args.repeats,
        backend=args.backend,
        preferred_provider=args.provider,
        live_llm=args.live_llm,
        enable_langfuse=args.langfuse,
    )
    if args.output_json:
        abs_out = os.path.abspath(args.output_json)
        os.makedirs(os.path.dirname(abs_out), exist_ok=True)
        with open(abs_out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=True)
    print(json.dumps({"batch_id": result["batch_id"], "model": result["model_label"], "summary": result["summary"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
