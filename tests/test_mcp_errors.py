import unittest
from types import SimpleNamespace

from mcp import StdioServerParameters

from claims_eval.mcp_client import (
    MCPConnectionError,
    MCPProtocolResponseError,
    MCPToolExecutionError,
    call_tool_sse,
    call_tool_stdio,
    list_tools_stdio,
    parse_tool_result,
)


class TestMCPDefensiveParsing(unittest.TestCase):
    def test_parse_none_raises(self):
        with self.assertRaises(MCPProtocolResponseError):
            parse_tool_result(None)

    def test_parse_empty_content_raises(self):
        res = SimpleNamespace(isError=False, content=[])
        with self.assertRaises(MCPProtocolResponseError):
            parse_tool_result(res)

    def test_parse_missing_text_attr_raises(self):
        res = SimpleNamespace(isError=False, content=[SimpleNamespace(type="image")])
        with self.assertRaises(MCPProtocolResponseError):
            parse_tool_result(res)

    def test_parse_malformed_json_raises(self):
        res = SimpleNamespace(isError=False, content=[SimpleNamespace(text="{not-json")])
        with self.assertRaises(MCPProtocolResponseError):
            parse_tool_result(res)

    def test_parse_non_dict_json_raises(self):
        res = SimpleNamespace(isError=False, content=[SimpleNamespace(text="[1, 2, 3]")])
        with self.assertRaises(MCPProtocolResponseError):
            parse_tool_result(res)

    def test_parse_is_error_raises_tool_execution_error(self):
        res = SimpleNamespace(isError=True, content=[SimpleNamespace(text="Invalid argument")])
        with self.assertRaises(MCPToolExecutionError):
            parse_tool_result(res)


class TestMCPLiveStdioAndConnectionErrors(unittest.IsolatedAsyncioTestCase):
    async def test_unknown_tool_raises_error(self):
        with self.assertRaises(MCPToolExecutionError):
            await call_tool_stdio("nonexistent_tool", {"case_id": "CASE-001"})

    async def test_negative_cents_raises_tool_error(self):
        with self.assertRaises(MCPToolExecutionError):
            await call_tool_stdio(
                "calculate_payout",
                {"loss_cents": -500, "deductible_cents": 0, "cap_cents": 5000000},
            )

    async def test_empty_case_id_raises_tool_error(self):
        with self.assertRaises(MCPToolExecutionError):
            await call_tool_stdio("get_claim_details", {"case_id": "   ", "backend": "local"})

    async def test_invalid_backend_raises_tool_error(self):
        with self.assertRaises(MCPToolExecutionError):
            await call_tool_stdio("get_claim_details", {"case_id": "CASE-001", "backend": "unknown_db"})

    async def test_stdio_connection_failure_raises_mcp_connection_error(self):
        bad_params = StdioServerParameters(command="/nonexistent_mcp_binary_xyz", args=[])
        with self.assertRaises(MCPConnectionError):
            await list_tools_stdio(server_params=bad_params)

    async def test_sse_unreachable_endpoint_raises_mcp_connection_error(self):
        with self.assertRaises(MCPConnectionError):
            await call_tool_sse("http://127.0.0.1:59999/sse", "get_claim_details", {"case_id": "CASE-001"}, timeout=1.0)


if __name__ == "__main__":
    unittest.main()
