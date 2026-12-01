import os
import unittest

from claims_eval.mcp_client import call_tool_stdio, list_tools_stdio


class TestMCPContracts(unittest.IsolatedAsyncioTestCase):
    async def test_list_tools_exposes_domain_tools(self):
        tools = await list_tools_stdio()
        self.assertIn("get_claim_details", tools)
        self.assertIn("calculate_payout", tools)

    async def test_get_claim_details_local_contract(self):
        res = await call_tool_stdio("get_claim_details", {"case_id": "CASE-001", "backend": "local"})
        self.assertEqual(res["schema_version"], "1.0")
        self.assertEqual(res["source"], "local")
        self.assertTrue(res["found"])
        self.assertEqual(res["claim"]["case_id"], "CASE-001")
        self.assertEqual(res["claim"]["loss_amount_dollars"], 4500.0)

    async def test_get_claim_details_not_found_contract(self):
        res = await call_tool_stdio("get_claim_details", {"case_id": "CASE-999", "backend": "local"})
        self.assertEqual(res["schema_version"], "1.0")
        self.assertEqual(res["source"], "local")
        self.assertFalse(res["found"])
        self.assertIsNone(res["claim"])
        self.assertIn("not found", res["error"].lower())

    async def test_calculate_payout_contract(self):
        res = await call_tool_stdio(
            "calculate_payout",
            {"loss_cents": 7161000, "deductible_cents": 100000, "cap_cents": 5000000},
        )
        self.assertEqual(res["schema_version"], "1.0")
        self.assertEqual(res["source"], "deterministic_money_engine")
        calc = res["calculation"]
        self.assertEqual(calc["net_payout_cents"], 5000000)
        self.assertTrue(calc["is_capped"])
        self.assertEqual(calc["formatted_net_payout"], "$50,000.00")


@unittest.skipUnless(
    os.environ.get("RUN_LIVE_SNOWFLAKE_TESTS") == "1",
    "Set RUN_LIVE_SNOWFLAKE_TESTS=1 to test live Snowflake MCP tool invocation",
)
class TestMCPLiveSnowflakeContract(unittest.IsolatedAsyncioTestCase):
    async def test_get_claim_details_snowflake_via_mcp(self):
        res = await call_tool_stdio(
            "get_claim_details",
            {"case_id": "CLM-FRAUD-0001", "backend": "snowflake"},
        )
        self.assertEqual(res["schema_version"], "1.0")
        self.assertEqual(res["source"], "snowflake")
        self.assertTrue(res["found"])
        self.assertEqual(res["claim"]["case_id"], "CLM-FRAUD-0001")


@unittest.skipUnless(
    os.environ.get("RUN_LIVE_DATABRICKS_TESTS") == "1",
    "Set RUN_LIVE_DATABRICKS_TESTS=1 to test live Databricks MCP tool invocation",
)
class TestMCPLiveDatabricksContract(unittest.IsolatedAsyncioTestCase):
    async def test_get_claim_details_databricks_via_mcp(self):
        res = await call_tool_stdio(
            "get_claim_details",
            {"case_id": "CLM-2026-001", "backend": "databricks"},
        )
        self.assertEqual(res["schema_version"], "1.0")
        self.assertEqual(res["source"], "databricks")
        self.assertTrue(res["found"])
        self.assertEqual(res["claim"]["case_id"], "CLM-2026-001")


if __name__ == "__main__":
    unittest.main()
