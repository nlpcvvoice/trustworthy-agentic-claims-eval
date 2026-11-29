import unittest
from claims_eval.money import (
    parse_dollar_to_cents,
    format_cents_to_dollar,
    calculate_illustrative_payout_cents
)

class TestMoneyEngine(unittest.TestCase):
    def test_parse_dollar_to_cents_float(self):
        self.assertEqual(parse_dollar_to_cents(4500.00), 450000)
        self.assertEqual(parse_dollar_to_cents(0.01), 1)
        self.assertEqual(parse_dollar_to_cents(0.00), 0)

    def test_parse_dollar_to_cents_string(self):
        self.assertEqual(parse_dollar_to_cents("$4,500.50"), 450050)
        self.assertEqual(parse_dollar_to_cents("123.45"), 12345)

    def test_parse_negative_raises_value_error(self):
        with self.assertRaises(ValueError):
            parse_dollar_to_cents(-10.00)

    def test_format_cents_to_dollar(self):
        self.assertEqual(format_cents_to_dollar(400000), "$4,000.00")
        self.assertEqual(format_cents_to_dollar(0), "$0.00")

    def test_standard_actuarial_calculation(self):
        # Loss $4,500, Deductible $500 -> Payout $4,000
        res = calculate_illustrative_payout_cents(450000, 50000, 5000000)
        self.assertEqual(res["net_payout_cents"], 400000)
        self.assertFalse(res["is_capped"])

    def test_deductible_exceeds_loss(self):
        # Loss $300, Deductible $500 -> Payout $0
        res = calculate_illustrative_payout_cents(30000, 50000, 5000000)
        self.assertEqual(res["net_payout_cents"], 0)
        self.assertFalse(res["is_capped"])

    def test_coverage_cap_applied(self):
        # Loss $80,000, Deductible $1,000, Cap $50,000 -> Payout $50,000
        res = calculate_illustrative_payout_cents(8000000, 100000, 5000000)
        self.assertEqual(res["net_payout_cents"], 5000000)
        self.assertTrue(res["is_capped"])

if __name__ == "__main__":
    unittest.main()
