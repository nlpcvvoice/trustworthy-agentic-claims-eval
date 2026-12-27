"""
Metadata-Gated BM25 Policy Retrieval (D4)
Enforces strict pre-filtering on policy_form, jurisdiction, and effective date window
before ranking eligible clauses via deterministic English Okapi BM25.
"""

import json
import math
import os
import re
from collections import Counter
from typing import Dict, List, Optional

from claims_eval.repository import _resolve_snowflake_credentials
from claims_eval.snowflake_guard import (
    DEFAULT_READONLY_ROLE,
    execute_read_only,
    validate_role_policy,
)
from claims_eval.schemas import PolicyClause, RetrievedPolicyClause


def tokenize_english(text: str) -> List[str]:
    """Fixed deterministic English alphanumeric tokenizer."""
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def filter_applicable_clauses(
    clauses: List[PolicyClause],
    policy_form: str,
    jurisdiction: Optional[str],
    incident_date: str,
) -> List[PolicyClause]:
    """
    Strictly filters policy clauses by form, jurisdiction, and effective date window.
    Returns empty list when no clause strictly satisfies all metadata constraints.
    """
    if not jurisdiction or not policy_form or not incident_date:
        return []

    target_form = policy_form.strip().upper()
    target_state = jurisdiction.strip().upper()
    target_date = incident_date.strip()

    return [
        clause
        for clause in clauses
        if clause.policy_form.strip().upper() == target_form
        and clause.jurisdiction.strip().upper() == target_state
        and clause.effective_from <= target_date <= clause.effective_to
    ]


def score_clauses_bm25(
    clauses: List[PolicyClause],
    query: str,
    top_k: int = 2,
    k1: float = 1.5,
    b: float = 0.75,
) -> List[RetrievedPolicyClause]:
    """Ranks eligible clauses deterministically using Okapi BM25."""
    if not clauses or top_k <= 0:
        return []

    query_tokens = tokenize_english(query)
    doc_tokens_list = [
        tokenize_english(f"{c.title} {c.peril} {c.text}") for c in clauses
    ]
    n_docs = len(clauses)
    avgdl = sum(len(toks) for toks in doc_tokens_list) / max(n_docs, 1)

    df: Dict[str, int] = {}
    for toks in doc_tokens_list:
        for term in set(toks):
            df[term] = df.get(term, 0) + 1

    scored: List[RetrievedPolicyClause] = []
    for clause, doc_tokens in zip(clauses, doc_tokens_list):
        dl = len(doc_tokens)
        tf_counts = Counter(doc_tokens)
        score = 0.0
        for term in query_tokens:
            if term not in tf_counts:
                continue
            tf = tf_counts[term]
            doc_freq = df.get(term, 0)
            # Standard Okapi BM25 IDF with non-negative smoothing for tiny corpora
            idf = math.log(1.0 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5))
            denom = tf + k1 * (1.0 - b + b * (dl / max(avgdl, 1.0)))
            score += idf * ((tf * (k1 + 1.0)) / max(denom, 1e-9))

        scored.append(
            RetrievedPolicyClause(
                citation_id=clause.citation_id,
                document_id=clause.document_id,
                section_id=clause.section_id,
                version=clause.version,
                jurisdiction=clause.jurisdiction,
                policy_form=clause.policy_form,
                title=clause.title,
                text=clause.text,
                bm25_score=round(max(0.0, score), 6),
            )
        )

    scored.sort(key=lambda r: (-r.bm25_score, r.document_id, r.section_id))
    return scored[:top_k]


class PolicyRetriever:
    """Unified retriever supporting local JSON fixtures and Snowflake POLICY_CLAUSES."""

    def __init__(self, clauses: Optional[List[PolicyClause]] = None, backend: str = "local"):
        self.backend = backend.strip().lower()
        self._clauses = clauses

    def _load_local_clauses(self) -> List[PolicyClause]:
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        fixture_path = os.path.join(base_dir, "data", "demo_policies", "clauses.json")
        with open(fixture_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        return [PolicyClause(**item) for item in raw]

    def _fetch_snowflake_clauses(
        self, policy_form: str, jurisdiction: str, incident_date: str
    ) -> List[PolicyClause]:
        import snowflake.connector

        cfg, tok = _resolve_snowflake_credentials()
        role = validate_role_policy(cfg.get("role", DEFAULT_READONLY_ROLE))
        conn = snowflake.connector.connect(
            account=cfg["account"],
            user=cfg["user"],
            password=tok,
            role=role,
            warehouse=cfg.get("warehouse", os.environ.get("SNOWFLAKE_WAREHOUSE", "ENTERPRISE_AI_WH")),
            database=cfg.get("database", os.environ.get("SNOWFLAKE_DATABASE", "ENTERPRISE_AI_DB")),
            schema=cfg.get("schema", os.environ.get("SNOWFLAKE_SCHEMA", "CLAIMS_SCHEMA")),
        )
        cursor = conn.cursor()
        try:
            query = """
            SELECT DOCUMENT_ID, SECTION_ID, POLICY_FORM, JURISDICTION,
                   TO_VARCHAR(EFFECTIVE_FROM, 'YYYY-MM-DD'),
                   TO_VARCHAR(EFFECTIVE_TO, 'YYYY-MM-DD'),
                   VERSION, PERIL, TITLE, TEXT
            FROM POLICY_CLAUSES
            WHERE UPPER(POLICY_FORM) = %s
              AND UPPER(JURISDICTION) = %s
              AND %s BETWEEN EFFECTIVE_FROM AND EFFECTIVE_TO;
            """
            execute_read_only(
                cursor,
                query,
                (policy_form.upper(), jurisdiction.upper(), incident_date),
            )
            return [
                PolicyClause(
                    document_id=row[0],
                    section_id=row[1],
                    policy_form=row[2],
                    jurisdiction=row[3],
                    effective_from=row[4],
                    effective_to=row[5],
                    version=row[6],
                    peril=row[7],
                    title=row[8],
                    text=row[9],
                )
                for row in cursor.fetchall()
            ]
        finally:
            cursor.close()
            conn.close()

    def search(
        self,
        query: str,
        policy_form: str = "AUTO-STANDARD",
        jurisdiction: Optional[str] = None,
        incident_date: str = "2026-05-12",
        top_k: int = 2,
    ) -> List[RetrievedPolicyClause]:
        """Filters eligible clauses strictly on metadata, then ranks top_k via BM25."""
        if not jurisdiction:
            return []

        if self._clauses is not None:
            eligible = filter_applicable_clauses(self._clauses, policy_form, jurisdiction, incident_date)
        elif self.backend == "snowflake":
            eligible = self._fetch_snowflake_clauses(policy_form, jurisdiction, incident_date)
        else:
            all_clauses = self._load_local_clauses()
            eligible = filter_applicable_clauses(all_clauses, policy_form, jurisdiction, incident_date)

        if not eligible:
            return []

        return score_clauses_bm25(eligible, query=query, top_k=top_k)


def get_default_retriever(backend: str = "local") -> PolicyRetriever:
    """Factory creating a PolicyRetriever for 'local' or 'snowflake' policy stores."""
    normalized = backend.strip().lower()
    if normalized == "snowflake":
        return PolicyRetriever(backend="snowflake")
    return PolicyRetriever(backend="local")
