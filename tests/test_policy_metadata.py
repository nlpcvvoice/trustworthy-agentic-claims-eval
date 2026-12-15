import json
import os
import unittest

from claims_eval.schemas import PolicyClause


class TestPolicyMetadata(unittest.TestCase):
    def setUp(self):
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        self.path = os.path.join(base_dir, "data", "demo_policies", "clauses.json")
        with open(self.path, "r", encoding="utf-8") as f:
            self.raw_clauses = json.load(f)
        self.clauses = [PolicyClause(**item) for item in self.raw_clauses]

    def test_minimum_corpus_coverage(self):
        self.assertGreaterEqual(len(self.clauses), 6)
        for clause in self.clauses:
            self.assertLessEqual(clause.effective_from, clause.effective_to)
            self.assertIn(":", clause.citation_id)

    def test_contains_versions_jurisdictions_and_forms(self):
        versions = {c.version for c in self.clauses}
        jurisdictions = {c.jurisdiction for c in self.clauses}
        forms = {c.policy_form for c in self.clauses}

        self.assertTrue({"v1.0", "v2.0", "v3.0"}.issubset(versions))
        self.assertTrue({"TX", "CA", "OH", "IL"}.issubset(jurisdictions))
        self.assertTrue({"AUTO-STANDARD", "AUTO-COMMERCIAL"}.issubset(forms))


if __name__ == "__main__":
    unittest.main()
