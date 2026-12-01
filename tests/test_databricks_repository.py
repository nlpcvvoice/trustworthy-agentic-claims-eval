import os
import unittest
from unittest.mock import MagicMock, patch

from claims_eval.baseline import run_baseline_investigation
from claims_eval.repository import (
    DatabricksClaimRepository,
    _resolve_databricks_credentials,
    get_default_repository,
)
from claims_eval.schemas import ClaimEvidenceInput, ProcessingStatus


class TestDatabricksRepositoryUnit(unittest.TestCase):
    def test_get_claim_maps_row_to_record(self):
        fake_cursor = MagicMock()
        fake_cursor.fetchone.return_value = (
            "CLM-2026-001",
            "POL-TX-9921",
            "2026-05-12",
            "TX",
            "Rear-end collision",
            8500.0,
            500.0,
            50000.0,
        )
        fake_conn = MagicMock()
        fake_conn.cursor.return_value = fake_cursor

        repo = DatabricksClaimRepository({"server_hostname": "dbx", "http_path": "/sql"}, "tok")
        repo._conn = fake_conn

        rec = repo.get_claim(" clm-2026-001 ")
        self.assertIsNotNone(rec)
        self.assertEqual(rec.case_id, "CLM-2026-001")
        self.assertEqual(rec.policy_id, "POL-TX-9921")
        self.assertEqual(rec.incident_city, "TX")
        self.assertEqual(rec.peril, "Rear-end collision")
        self.assertEqual(rec.loss_amount_dollars, 8500.0)
        fake_cursor.execute.assert_called_once()
        fake_cursor.close.assert_called_once()

    def test_get_claim_missing_returns_none(self):
        fake_cursor = MagicMock()
        fake_cursor.fetchone.return_value = None
        fake_conn = MagicMock()
        fake_conn.cursor.return_value = fake_cursor

        repo = DatabricksClaimRepository({"server_hostname": "dbx", "http_path": "/sql"}, "tok")
        repo._conn = fake_conn

        self.assertIsNone(repo.get_claim("CLM-MISSING"))
        fake_cursor.close.assert_called_once()

    def test_list_case_ids(self):
        fake_cursor = MagicMock()
        fake_cursor.fetchall.return_value = [("CLM-2026-001",), ("CLM-2026-002",)]
        fake_conn = MagicMock()
        fake_conn.cursor.return_value = fake_cursor

        repo = DatabricksClaimRepository({"server_hostname": "dbx", "http_path": "/sql"}, "tok")
        repo._conn = fake_conn

        self.assertEqual(repo.list_case_ids(), ["CLM-2026-001", "CLM-2026-002"])
        fake_cursor.close.assert_called_once()

    def test_resolve_credentials_from_env(self):
        env_patch = {
            "DATABRICKS_SERVER_HOSTNAME": "test.cloud.databricks.com",
            "DATABRICKS_HTTP_PATH": "/sql/1.0/warehouses/test",
            "DATABRICKS_TOKEN": "dapi_dummy_token",
        }
        with patch.dict(os.environ, env_patch, clear=False):
            cfg, tok = _resolve_databricks_credentials()
        self.assertEqual(cfg["server_hostname"], "test.cloud.databricks.com")
        self.assertEqual(cfg["http_path"], "/sql/1.0/warehouses/test")
        self.assertEqual(tok, "dapi_dummy_token")


@unittest.skipUnless(
    os.environ.get("RUN_LIVE_DATABRICKS_TESTS") == "1",
    "Set RUN_LIVE_DATABRICKS_TESTS=1 to run live Databricks cloud verification",
)
class TestDatabricksRepositoryLive(unittest.TestCase):
    def test_live_databricks_baseline_e2e(self):
        repo = get_default_repository("databricks")
        try:
            ids = repo.list_case_ids()
            self.assertTrue(len(ids) > 0)
            target_id = "CLM-2026-001" if "CLM-2026-001" in ids else ids[0]
            out = run_baseline_investigation(ClaimEvidenceInput(case_id=target_id), repo=repo)
            self.assertEqual(out.status, ProcessingStatus.COMPLETE)
            self.assertIsNotNone(out.calculation)
            self.assertGreater(out.calculation.net_payout_cents, 0)
        finally:
            repo.close()


if __name__ == "__main__":
    unittest.main()
