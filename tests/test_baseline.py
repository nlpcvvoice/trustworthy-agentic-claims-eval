import unittest
from claims_eval.schemas import ClaimEvidenceInput, ProcessingStatus
from claims_eval.baseline import run_baseline_investigation
from claims_eval.repository import LocalJsonClaimRepository

class TestBaselinePipeline(unittest.TestCase):
    def setUp(self):
        self.repo = LocalJsonClaimRepository()

    def test_baseline_case_001_success(self):
        inp = ClaimEvidenceInput(case_id="CASE-001")
        res = run_baseline_investigation(inp, repo=self.repo)
        self.assertEqual(res.status, ProcessingStatus.COMPLETE)
        self.assertIsNotNone(res.calculation)
        self.assertEqual(res.calculation.net_payout_cents, 400000)
        self.assertEqual(res.calculation.formatted_net_payout, "$4,000.00")

    def test_baseline_case_002_zero_payout(self):
        inp = ClaimEvidenceInput(case_id="CASE-002")
        res = run_baseline_investigation(inp, repo=self.repo)
        self.assertEqual(res.status, ProcessingStatus.COMPLETE)
        self.assertEqual(res.calculation.net_payout_cents, 0)
        self.assertEqual(res.calculation.formatted_net_payout, "$0.00")

    def test_baseline_case_003_needs_review(self):
        inp = ClaimEvidenceInput(case_id="CASE-003")
        res = run_baseline_investigation(inp, repo=self.repo)
        self.assertEqual(res.status, ProcessingStatus.NEEDS_REVIEW)
        self.assertIsNone(res.calculation)
        self.assertTrue(len(res.missing_or_conflicting_fields) > 0)

    def test_baseline_case_004_capped(self):
        inp = ClaimEvidenceInput(case_id="CASE-004")
        res = run_baseline_investigation(inp, repo=self.repo)
        self.assertEqual(res.status, ProcessingStatus.COMPLETE)
        self.assertEqual(res.calculation.net_payout_cents, 5000000)
        self.assertTrue(res.calculation.is_capped)

    def test_baseline_unknown_case(self):
        inp = ClaimEvidenceInput(case_id="CASE-999")
        res = run_baseline_investigation(inp, repo=self.repo)
        self.assertEqual(res.status, ProcessingStatus.NEEDS_REVIEW)
        self.assertIn("case_not_found", res.missing_or_conflicting_fields)

if __name__ == "__main__":
    unittest.main()
