import unittest

from claims_eval.repeatability import compute_repeatability_summary, run_repeatability_experiment


class TestRepeatabilityMetrics(unittest.TestCase):
    def test_distinguishes_single_run_rate_pass_at_k_and_pass_caret_k(self):
        trials = {
            "GD-01": [
                {"all_passed": True, "latency_seconds": 1.0, "fallback_triggered": False},
                {"all_passed": False, "latency_seconds": 1.5, "fallback_triggered": True},
                {"all_passed": True, "latency_seconds": 1.2, "fallback_triggered": False},
            ],
            "GD-02": [
                {"all_passed": True, "latency_seconds": 0.9, "fallback_triggered": False},
                {"all_passed": True, "latency_seconds": 1.0, "fallback_triggered": False},
                {"all_passed": True, "latency_seconds": 1.1, "fallback_triggered": False},
            ],
        }
        summary = compute_repeatability_summary(trials, repeats=3)
        self.assertEqual(summary["total_runs"], 6)
        self.assertEqual(summary["total_passed_runs"], 5)
        self.assertAlmostEqual(summary["single_run_success_rate"], round(5 / 6, 4))
        self.assertEqual(summary["pass_at_3"], 1.0)
        self.assertEqual(summary["pass_caret_3"], 0.5)
        self.assertEqual(summary["total_fallbacks"], 1)
        self.assertIn("Never substitute pass@3", summary["methodology_note"])

    def test_holdout_case_ids_are_rejected(self):
        with self.assertRaises(ValueError):
            run_repeatability_experiment(case_ids=["GD-03"], repeats=3, live_llm=False)

    def test_offline_repeatability_run_6x3(self):
        res = run_repeatability_experiment(repeats=3, backend="local", live_llm=False, enable_langfuse=False)
        self.assertEqual(res["summary"]["case_count"], 6)
        self.assertEqual(res["summary"]["total_runs"], 18)
        self.assertEqual(res["summary"]["single_run_success_rate"], 1.0)
        self.assertEqual(res["summary"]["pass_caret_3"], 1.0)


if __name__ == "__main__":
    unittest.main()
