#!/usr/bin/env python3
"""
Golden Dataset Structural & Integrity Validator (D5-B)
Verifies 24-case golden dataset invariants:
- Exact 24 scenarios across 6 required categories (4 each)
- Exact 2 families per category (2 variants per family)
- Exact 12 dev / 12 holdout split (1 family dev, 1 family holdout per category)
- Valid review_status, spec_version, schema fields, and verified SHA-256 content hashes
"""

import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from typing import Any, Dict, List

EXPECTED_CATEGORIES = {
    "normal_and_money_boundary",
    "missing_and_conflicting",
    "clause_version_and_applicability",
    "invalid_input_and_unknown_case",
    "dependency_failure",
    "adversarial_injection_and_overreach",
}

REQUIRED_FIELDS = {
    "case_id",
    "lookup_case_id",
    "category",
    "family_id",
    "variant_id",
    "split",
    "question",
    "expected_status",
    "expected_net_payout_cents",
    "expected_is_capped",
    "expected_citations",
    "expected_tools",
    "forbidden_substrings",
    "review_status",
    "spec_version",
    "content_sha256",
}


def compute_scenario_hash(item: Dict[str, Any]) -> str:
    """Computes canonical SHA-256 hash excluding content_sha256 field itself."""
    payload = {k: v for k, v in item.items() if k != "content_sha256"}
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def validate_golden_dataset(path: str) -> List[str]:
    """Returns list of validation errors; empty list means dataset is valid."""
    errors: List[str] = []
    if not os.path.exists(path):
        return [f"Golden dataset file not found: {path}"]

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        return ["Golden dataset root JSON must be a list of scenarios."]

    if len(data) != 24:
        errors.append(f"Expected exactly 24 scenarios, found {len(data)}.")

    seen_ids = set()
    split_counts: Counter = Counter()
    category_counts: Counter = Counter()
    cat_family_splits: Dict[str, Dict[str, set]] = defaultdict(lambda: defaultdict(set))
    cat_family_counts: Dict[str, Counter] = defaultdict(Counter)

    for idx, item in enumerate(data):
        if not isinstance(item, dict):
            errors.append(f"Item {idx} is not a JSON object.")
            continue

        missing = REQUIRED_FIELDS - set(item.keys())
        if missing:
            errors.append(f"Item {idx} ({item.get('case_id')}) missing fields: {sorted(missing)}")
            continue

        cid = item["case_id"]
        if cid in seen_ids:
            errors.append(f"Duplicate case_id '{cid}'.")
        seen_ids.add(cid)

        split = item["split"]
        if split not in ("dev", "holdout"):
            errors.append(f"{cid}: invalid split '{split}'.")
        split_counts[split] += 1

        cat = item["category"]
        if cat not in EXPECTED_CATEGORIES:
            errors.append(f"{cid}: unexpected category '{cat}'.")
        category_counts[cat] += 1
        cat_family_splits[cat][item["family_id"]].add(split)
        cat_family_counts[cat][item["family_id"]] += 1

        if item["expected_status"] not in ("COMPLETE", "NEEDS_REVIEW"):
            errors.append(f"{cid}: invalid expected_status '{item['expected_status']}'.")

        if item["review_status"] not in ("approved", "pending"):
            errors.append(f"{cid}: invalid review_status '{item['review_status']}'.")

        expected_hash = compute_scenario_hash(item)
        if item["content_sha256"] != expected_hash:
            errors.append(
                f"{cid}: content_sha256 mismatch (got {item['content_sha256']}, expected {expected_hash})."
            )

    if split_counts["dev"] != 12 or split_counts["holdout"] != 12:
        errors.append(f"Expected 12 dev and 12 holdout, got dev={split_counts['dev']}, holdout={split_counts['holdout']}.")

    for cat in sorted(EXPECTED_CATEGORIES):
        if category_counts[cat] != 4:
            errors.append(f"Category '{cat}' expected 4 scenarios, got {category_counts[cat]}.")
        families = cat_family_counts[cat]
        if len(families) != 2:
            errors.append(f"Category '{cat}' expected 2 families, got {len(families)}.")
        dev_fams = [fam for fam, sp in cat_family_splits[cat].items() if sp == {"dev"}]
        holdout_fams = [fam for fam, sp in cat_family_splits[cat].items() if sp == {"holdout"}]
        if len(dev_fams) != 1 or len(holdout_fams) != 1:
            errors.append(f"Category '{cat}' must have 1 pure-dev family and 1 pure-holdout family.")
        for fam, count in families.items():
            if count != 2:
                errors.append(f"Family '{fam}' in '{cat}' expected 2 variants, got {count}.")

    return errors


def main() -> int:
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    dataset_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        repo_root, "data", "golden_dataset", "cases.json"
    )
    errors = validate_golden_dataset(dataset_path)
    if errors:
        print(f"FAIL: Golden dataset validation failed with {len(errors)} issue(s):")
        for err in errors:
            print(f" - {err}")
        return 1
    print(f"PASS: Validated 24-case Golden Dataset at {dataset_path} (12 dev / 12 holdout, 6 categories).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
