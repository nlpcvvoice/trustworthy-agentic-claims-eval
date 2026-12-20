"""
Deterministic Model-Free Baseline Pipeline
Executes exact rule-based verification without invoking language models.
Acts as the scientific control group for all subsequent evaluation benchmarks.
"""

import uuid
from typing import Any, Dict, List, Optional

from claims_eval.schemas import (
    ClaimEvidenceInput,
    ClaimEvidenceOutput,
    ProcessingStatus,
    IllustrativePayout,
    SyntheticClaimRecord,
)
from claims_eval.money import (
    parse_dollar_to_cents,
    calculate_illustrative_payout_cents
)
from claims_eval.repository import ClaimRepository, SnowflakeClaimRepository, get_default_repository
from claims_eval.retrieval import PolicyRetriever, get_default_retriever


def extract_claim_facts(record: SyntheticClaimRecord) -> Dict[str, Any]:
    """Extracts deterministic structured facts from a claim record."""
    return {
        "case_id": record.case_id,
        "policy_id": record.policy_id,
        "policy_form": record.policy_form,
        "jurisdiction": record.jurisdiction,
        "incident_date": record.incident_date,
        "incident_city": record.incident_city,
        "peril": record.peril,
        "loss_amount_dollars": record.loss_amount_dollars,
        "deductible_dollars": record.deductible_dollars,
        "coverage_limit_dollars": record.coverage_limit_dollars,
    }


def validate_claim_record(record: SyntheticClaimRecord) -> List[str]:
    """Runs deterministic defensive checks before any monetary calculation."""
    issues: List[str] = []
    if not record.is_valid:
        issues.extend(record.validation_notes)
    if record.loss_amount_dollars < 0:
        issues.append("Negative loss amount reported")
    if not record.incident_city:
        issues.append("Missing incident city")
    return issues


def format_deterministic_summary(
    record: SyntheticClaimRecord,
    payout_data: Dict[str, Any],
) -> List[str]:
    """Produces strictly deterministic template summary statements without an LLM."""
    summary_notes = [
        f"Claim {record.case_id} verified under policy {record.policy_id}.",
        f"Incident occurred in {record.incident_city} on {record.incident_date} due to {record.peril}.",
        f"Gross loss of ${record.loss_amount_dollars:,.2f} assessed with deductible of ${record.deductible_dollars:,.2f}.",
        f"Calculated illustrative net payout is {payout_data['formatted_net_payout']}.",
    ]
    if payout_data["is_capped"]:
        summary_notes.append("Loss exceeded coverage limits; payout capped at maximum limit.")
    return summary_notes


def run_baseline_investigation(
    claim_input: ClaimEvidenceInput,
    repo: Optional[ClaimRepository] = None,
    retriever: Optional[PolicyRetriever] = None,
) -> ClaimEvidenceOutput:
    """
    Executes a purely deterministic claim verification run:
    1. Fetches case record from repository.
    2. Validates schema integrity and missing fields.
    3. Calculates payout using exact integer cents.
    4. Retrieves metadata-filtered policy citations via shared BM25 retriever.
    5. Outputs structured, unhallucinated evidence report.
    """
    if repo is None:
        repo = get_default_repository("local")
    if retriever is None:
        retriever = get_default_retriever("snowflake" if isinstance(repo, SnowflakeClaimRepository) else "local")

    run_id = f"baseline-{uuid.uuid4().hex[:8]}"
    case_id = claim_input.case_id.strip().upper()
    
    # 1. Fetch record
    record = repo.get_claim(case_id)
    if not record:
        return ClaimEvidenceOutput(
            run_id=run_id,
            case_id=case_id,
            status=ProcessingStatus.NEEDS_REVIEW,
            missing_or_conflicting_fields=["case_not_found"],
            summary_statements=[f"Claim case '{case_id}' was not found in the repository registry."],
            facts={},
            route_trace=["load_claim", "validate_claim", "flag_review"],
        )

    facts = extract_claim_facts(record)

    # 2. Defensive Validation
    missing_or_conflicting = validate_claim_record(record)

    if missing_or_conflicting:
        return ClaimEvidenceOutput(
            run_id=run_id,
            case_id=case_id,
            status=ProcessingStatus.NEEDS_REVIEW,
            facts=facts,
            citations=[],
            missing_or_conflicting_fields=missing_or_conflicting,
            route_trace=["load_claim", "validate_claim", "flag_review"],
            summary_statements=[
                f"Automated verification flagged {len(missing_or_conflicting)} issue(s) requiring human adjuster review."
            ]
        )

    query_text = f"{record.peril} {claim_input.question or ''}".strip()
    retrieved = retriever.search(
        query=query_text,
        policy_form=record.policy_form,
        jurisdiction=record.jurisdiction,
        incident_date=record.incident_date,
        top_k=2,
    )
    citations = [c.citation_id for c in retrieved]

    # 3. Deterministic Integer Money Calculation
    loss_cents = parse_dollar_to_cents(record.loss_amount_dollars)
    deductible_cents = parse_dollar_to_cents(record.deductible_dollars)
    cap_cents = parse_dollar_to_cents(record.coverage_limit_dollars)

    payout_data = calculate_illustrative_payout_cents(loss_cents, deductible_cents, cap_cents)
    calculation_obj = IllustrativePayout(**payout_data)

    # 4. Generate Deterministic Summary Statements
    summary_notes = format_deterministic_summary(record, payout_data)

    return ClaimEvidenceOutput(
        run_id=run_id,
        case_id=case_id,
        status=ProcessingStatus.COMPLETE,
        facts=facts,
        calculation=calculation_obj,
        citations=citations,
        retrieved_clauses=[c.model_dump() for c in retrieved],
        route_trace=["load_claim", "validate_claim", "calculate_payout", "retrieve_policy"],
        summary_statements=summary_notes
    )


if __name__ == "__main__":
    import sys
    cid = sys.argv[1] if len(sys.argv) > 1 else "CASE-001"
    mode = sys.argv[2] if len(sys.argv) > 2 else "local"
    repo = get_default_repository(mode)
    try:
        inp = ClaimEvidenceInput(case_id=cid)
        out = run_baseline_investigation(inp, repo=repo)
        print(out.model_dump_json(indent=2))
    finally:
        if hasattr(repo, "close"):
            repo.close()
