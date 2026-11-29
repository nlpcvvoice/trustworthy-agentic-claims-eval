import unittest
from claims_eval.repository import LocalJsonClaimRepository

class TestClaimRepository(unittest.TestCase):
    def setUp(self):
        self.repo = LocalJsonClaimRepository()

    def test_list_case_ids(self):
        ids = self.repo.list_case_ids()
        self.assertIn("CASE-001", ids)
        self.assertIn("CASE-002", ids)
        self.assertIn("CASE-003", ids)
        self.assertIn("CASE-004", ids)

    def test_get_valid_claim(self):
        c1 = self.repo.get_claim("CASE-001")
        self.assertIsNotNone(c1)
        self.assertEqual(c1.loss_amount_dollars, 4500.00)
        self.assertEqual(c1.deductible_dollars, 500.00)
        self.assertTrue(c1.is_valid)

    def test_get_invalid_claim(self):
        c3 = self.repo.get_claim("CASE-003")
        self.assertIsNotNone(c3)
        self.assertFalse(c3.is_valid)
        self.assertIn("Negative loss amount", c3.validation_notes)

    def test_unknown_case_returns_none(self):
        unknown = self.repo.get_claim("CASE-999")
        self.assertIsNone(unknown)

if __name__ == "__main__":
    unittest.main()
