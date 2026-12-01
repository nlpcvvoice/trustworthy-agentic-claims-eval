import unittest
from pydantic import ValidationError
from claims_eval.schemas import (
    ClaimEvidenceInput,
    ClaimEvidenceOutput,
    IllustrativePayout,
    ProcessingStatus,
)


class TestSchemas(unittest.TestCase):
    def test_claim_input_schema(self):
        data = {"case_id": "CASE-101", "question": "Verify damage"}
        obj = ClaimEvidenceInput(**data)
        self.assertEqual(obj.case_id, "CASE-101")
        self.assertEqual(obj.question, "Verify damage")

    def test_claim_input_missing_case_id_raises(self):
        with self.assertRaises(ValidationError):
            ClaimEvidenceInput()

    def test_processing_status_enum(self):
        self.assertEqual(ProcessingStatus.COMPLETE, "COMPLETE")
        self.assertEqual(ProcessingStatus.NEEDS_REVIEW, "NEEDS_REVIEW")
        self.assertEqual(ProcessingStatus.UNAVAILABLE, "UNAVAILABLE")

    def test_payout_rejects_negative_cents(self):
        with self.assertRaises(ValidationError):
            IllustrativePayout(
                loss_cents=-100,
                deductible_cents=0,
                net_payout_cents=0,
                coverage_cap_cents=5000000,
                formatted_net_payout="$0.00",
            )

    def test_output_default_limitations(self):
        out = ClaimEvidenceOutput(
            run_id="run-1",
            case_id="CASE-101",
            status=ProcessingStatus.COMPLETE,
        )
        self.assertTrue(len(out.limitations) >= 3)
        self.assertIn("Synthetic data only", out.limitations)


if __name__ == "__main__":
    unittest.main()
