import json
import os
import unittest

from claims_eval.langfuse_experiments import (
    build_sanitized_dev_items,
    check_score_parity,
    sync_and_run_langfuse_experiment,
)


class TestLangfuseExperiments(unittest.TestCase):
    def test_sanitized_items_strictly_exclude_holdout(self):
        items, allowed = build_sanitized_dev_items()
        self.assertEqual(len(items), 12)
        self.assertTrue(all(sc["split"] == "dev" for sc in items))
        self.assertTrue(len(allowed) >= 1)

    def test_offline_mode_runs_without_langfuse_or_network(self):
        res = sync_and_run_langfuse_experiment(
            case_ids=["GD-01", "GD-02", "GD-05", "GD-09"],
            enable_langfuse=False,
            write_snowflake=False,
        )
        self.assertEqual(res["mode"], "offline")
        self.assertFalse(res["synced"])
        self.assertEqual(res["item_count"], 4)
        self.assertTrue(res["parity_ok"])
        self.assertEqual(res["snowflake_rows_written"], 0)
        for item in res["local_results"]:
            self.assertEqual(item["scores"]["all_passed"], 1.0)

    def test_parity_check_detects_exact_match_and_mismatch(self):
        local = {"GD-01": {"money_accuracy": 1.0, "status_match": 1.0, "citation_validity": None}}
        ok, errs = check_score_parity(local, {"GD-01": {"money_accuracy": 1.0, "status_match": 1.0}})
        self.assertTrue(ok)
        self.assertEqual(errs, [])

        bad_ok, bad_errs = check_score_parity(local, {"GD-01": {"money_accuracy": 0.0, "status_match": 1.0}})
        self.assertFalse(bad_ok)
        self.assertTrue(any("GD-01.money_accuracy" in e for e in bad_errs))

        miss_ok, miss_errs = check_score_parity(local, {})
        self.assertFalse(miss_ok)
        self.assertIn("GD-01:missing_on_platform", miss_errs)


@unittest.skipUnless(
    os.environ.get("RUN_LIVE_D11_EXPERIMENTS") == "1",
    "Set RUN_LIVE_D11_EXPERIMENTS=1 to sync synthetic dev dataset/experiment to Langfuse v4 and Snowflake w2-exp",
)
class TestLangfuseExperimentsLive(unittest.TestCase):
    def test_live_langfuse_v4_dataset_experiment_and_snowflake_parity(self):
        res = sync_and_run_langfuse_experiment(
            dataset_name="claims-eval-w2-dev",
            case_ids=["GD-01", "GD-02", "GD-05", "GD-09"],
            enable_langfuse=True,
            write_snowflake=True,
        )
        self.assertEqual(res["mode"], "langfuse_v4")
        self.assertTrue(res["synced"])
        self.assertTrue(res["parity_ok"], f"Mismatches: {res['parity_mismatches']}")
        self.assertEqual(res["item_count"], 4)
        self.assertEqual(res["snowflake_rows_written"], 4)
        print("D11_LIVE_EXPERIMENT:", json.dumps({k: v for k, v in res.items() if k != "local_results"}))


if __name__ == "__main__":
    unittest.main()
