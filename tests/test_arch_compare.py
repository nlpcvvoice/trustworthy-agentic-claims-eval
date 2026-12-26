import os
import tempfile
import unittest

from claims_eval.arch_compare import render_architecture_comparison_html, run_architecture_comparison


class TestArchitectureComparison(unittest.TestCase):
    def test_offline_three_way_comparison_and_html_report(self):
        res = run_architecture_comparison(
            case_ids=["GD-01", "GD-02", "GD-05"],
            backend="local",
            live_llm=False,
            enable_langfuse=False,
        )
        agg = res["aggregates"]
        self.assertEqual(set(agg.keys()), {"baseline", "fixed_workflow", "bounded_agent"})
        self.assertEqual(agg["baseline"]["total_model_calls"], 0)
        self.assertEqual(agg["baseline"]["passed_cases"], 3)
        self.assertEqual(agg["fixed_workflow"]["passed_cases"], 3)
        self.assertEqual(agg["bounded_agent"]["passed_cases"], 3)

        with tempfile.TemporaryDirectory() as tmpdir:
            html_path = os.path.join(tmpdir, "architecture_comparison_w2.html")
            render_architecture_comparison_html(res, html_path)
            content = open(html_path, "r", encoding="utf-8").read()
            self.assertIn("baseline", content)
            self.assertIn("fixed_workflow", content)
            self.assertIn("bounded_agent", content)


if __name__ == "__main__":
    unittest.main()
