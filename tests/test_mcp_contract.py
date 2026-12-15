import contextlib
import os
import socket
import subprocess
import sys
import time
import unittest

from claims_eval.graph import run_agent_investigation
from claims_eval.mcp_client import call_tool_sse, call_tool_stdio, list_tools_sse, list_tools_stdio
from claims_eval.schemas import ClaimEvidenceInput, ProcessingStatus


def _reserve_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@contextlib.contextmanager
def _running_sse_mcp_server():
    port = _reserve_free_port()
    env = os.environ.copy()
    repo_src = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo_src}{os.pathsep}{existing_pp}" if existing_pp else repo_src
    env["MCP_TRANSPORT"] = "sse"
    env["PORT"] = str(port)

    proc = subprocess.Popen(
        [sys.executable, "-m", "claims_eval.mcp_server"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.time() + 10.0
        while time.time() < deadline:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                if sock.connect_ex(("127.0.0.1", port)) == 0:
                    break
            time.sleep(0.1)
        else:
            raise TimeoutError(f"SSE MCP server did not listen on port {port} in time.")
        yield f"http://127.0.0.1:{port}/sse"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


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

    async def test_snowflake_via_real_sse_mcp_server(self):
        with _running_sse_mcp_server() as sse_url:
            tools = await list_tools_sse(sse_url, timeout=5.0)
            self.assertIn("search_demo_policy", tools)
            claim_res = await call_tool_sse(
                sse_url,
                "get_claim_details",
                {"case_id": "CLM-FRAUD-0001", "backend": "snowflake"},
            )
            self.assertTrue(claim_res["found"])
            self.assertEqual(claim_res["source"], "snowflake")
            policy_res = await call_tool_sse(
                sse_url,
                "search_demo_policy",
                {
                    "query": "Single Vehicle Collision deductible",
                    "policy_form": "AUTO-STANDARD",
                    "jurisdiction": "OH",
                    "incident_date": "2026-05-12",
                    "backend": "snowflake",
                },
            )
            self.assertEqual(policy_res["source"], "snowflake")
            self.assertIn("POL-OH-AUTO-2026:SEC-3.1", policy_res["citations"])


class TestMCPSSEContract(unittest.TestCase):
    def test_langgraph_executes_via_real_sse_mcp_server(self):
        with _running_sse_mcp_server() as sse_url:
            out = run_agent_investigation(
                ClaimEvidenceInput(case_id="CASE-001", question="Verify collision payout"),
                backend="local",
                use_mcp=True,
                mcp_sse_url=sse_url,
                summarizer=lambda facts, calc, q, callbacks=None, retrieved_clauses=None: [
                    f"Verified {facts['case_id']} via SSE MCP with payout {calc['formatted_net_payout']}."
                ],
                enable_langfuse=False,
            )
            self.assertEqual(out.status, ProcessingStatus.COMPLETE)
            self.assertEqual(out.calculation.net_payout_cents, 400000)
            self.assertIn("POL-TX-AUTO-2026:SEC-2.1", out.citations)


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
