import os
import unittest
from unittest.mock import MagicMock, patch

from claims_eval.baseline import run_baseline_investigation
from claims_eval.repository import (
    SnowflakeClaimRepository,
    _resolve_snowflake_credentials,
    get_default_repository,
)
from claims_eval.schemas import ClaimEvidenceInput, ProcessingStatus


class TestSnowflakeRepositoryUnit(unittest.TestCase):
    def test_get_claim_maps_row_to_record(self):
        fake_cursor = MagicMock()
        fake_cursor.fetchone.return_value = (
            "CLM-FRAUD-0001",
            "POL-CLM-FRAUD-0001",
            "2026-05-12",
            "Columbus",
            "Single Vehicle Collision",
            71610.0,
            1000.0,
            50000.0,
        )
        fake_conn = MagicMock()
        fake_conn.cursor.return_value = fake_cursor

        repo = SnowflakeClaimRepository({"account": "acc", "user": "usr"}, "tok")
        repo._conn = fake_conn

        rec = repo.get_claim(" clm-fraud-0001 ")
        self.assertIsNotNone(rec)
        self.assertEqual(rec.case_id, "CLM-FRAUD-0001")
        self.assertEqual(rec.incident_city, "Columbus")
        self.assertEqual(rec.peril, "Single Vehicle Collision")
        self.assertEqual(rec.loss_amount_dollars, 71610.0)
        self.assertEqual(rec.deductible_dollars, 1000.0)
        fake_cursor.execute.assert_called_once()
        fake_cursor.close.assert_called_once()

    def test_get_claim_missing_returns_none(self):
        fake_cursor = MagicMock()
        fake_cursor.fetchone.return_value = None
        fake_conn = MagicMock()
        fake_conn.cursor.return_value = fake_cursor

        repo = SnowflakeClaimRepository({"account": "acc", "user": "usr"}, "tok")
        repo._conn = fake_conn

        self.assertIsNone(repo.get_claim("CLM-MISSING"))
        fake_cursor.close.assert_called_once()

    def test_list_case_ids(self):
        fake_cursor = MagicMock()
        fake_cursor.fetchall.return_value = [("CLM-FRAUD-0001",), ("CLM-FRAUD-0002",)]
        fake_conn = MagicMock()
        fake_conn.cursor.return_value = fake_cursor

        repo = SnowflakeClaimRepository({"account": "acc", "user": "usr"}, "tok")
        repo._conn = fake_conn

        ids = repo.list_case_ids()
        self.assertEqual(ids, ["CLM-FRAUD-0001", "CLM-FRAUD-0002"])
        fake_cursor.close.assert_called_once()

    def test_resolve_credentials_from_env(self):
        env_patch = {
            "SNOWFLAKE_ACCOUNT": "test-acct",
            "SNOWFLAKE_USER": "test-user",
            "SNOWFLAKE_PASSWORD": "test-password",
            "SNOWFLAKE_DATABASE": "TEST_DB",
            "SNOWFLAKE_WAREHOUSE": "TEST_WH",
            "SNOWFLAKE_SCHEMA": "TEST_SCHEMA",
        }
        with patch.dict(os.environ, env_patch, clear=False):
            cfg, tok = _resolve_snowflake_credentials()
        self.assertEqual(cfg["account"], "test-acct")
        self.assertEqual(cfg["database"], "TEST_DB")
        self.assertEqual(tok, "test-password")


@unittest.skipUnless(
    os.environ.get("RUN_LIVE_SNOWFLAKE_TESTS") == "1",
    "Set RUN_LIVE_SNOWFLAKE_TESTS=1 to run live Snowflake cloud verification",
)
class TestSnowflakeRepositoryLive(unittest.TestCase):
    def test_live_snowflake_baseline_e2e(self):
        repo = get_default_repository("snowflake")
        try:
            case_ids = repo.list_case_ids()
            self.assertTrue(len(case_ids) > 0)
            target_id = "CLM-FRAUD-0001" if "CLM-FRAUD-0001" in case_ids else case_ids[0]
            out = run_baseline_investigation(ClaimEvidenceInput(case_id=target_id), repo=repo)
            self.assertEqual(out.status, ProcessingStatus.COMPLETE)
            self.assertIsNotNone(out.calculation)
            self.assertGreater(out.calculation.net_payout_cents, 0)
        finally:
            repo.close()


if __name__ == "__main__":
    unittest.main()
