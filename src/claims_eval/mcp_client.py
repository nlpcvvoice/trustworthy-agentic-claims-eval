"""
Defensive MCP 2.x Client for Claims Evaluation Workbench.
Validates tool discovery, tool call responses, malformed payloads,
business errors, and transport connection failures without blind assumptions.
"""

import json
import os
import sys
from typing import Any, Dict, List, Optional

from mcp import ClientSession, StdioServerParameters
from mcp.client.sse import sse_client
from mcp.client.stdio import stdio_client


class MCPClientError(RuntimeError):
    """Base error for defensive MCP client failures."""


class MCPConnectionError(MCPClientError):
    """Raised when transport connection setup or communication fails."""


class MCPToolExecutionError(MCPClientError):
    """Raised when the MCP server flags a tool execution error (isError=True)."""


class MCPProtocolResponseError(MCPClientError):
    """Raised when a tool response violates expected MCP content or JSON structure."""


def parse_tool_result(result: Any) -> Dict[str, Any]:
    """Safely extracts and parses JSON payload from an MCP CallToolResult."""
    if result is None:
        raise MCPProtocolResponseError("Received None instead of CallToolResult.")

    content = getattr(result, "content", None)
    # mcp 2.x uses snake_case 'is_error'; support camelCase 'isError' fallback for mocks/legacy
    is_error = bool(getattr(result, "is_error", getattr(result, "isError", False)))

    text_payload: Optional[str] = None
    if isinstance(content, list) and len(content) > 0:
        first_item = content[0]
        raw_text = getattr(first_item, "text", None)
        if isinstance(raw_text, str):
            text_payload = raw_text

    if is_error:
        detail = text_payload or "MCP tool returned isError=True with no diagnostic text."
        raise MCPToolExecutionError(detail)

    if not isinstance(content, list) or len(content) == 0:
        raise MCPProtocolResponseError("MCP tool response missing non-empty 'content' list.")

    if text_payload is None:
        raise MCPProtocolResponseError("MCP tool response content[0] missing string 'text' field.")

    try:
        parsed = json.loads(text_payload)
    except json.JSONDecodeError as exc:
        raise MCPProtocolResponseError(f"MCP tool response content[0].text is not valid JSON: {exc}") from exc

    if not isinstance(parsed, dict):
        raise MCPProtocolResponseError("MCP tool response JSON payload must be a JSON object.")

    return parsed


def default_stdio_server_params(env_overrides: Optional[Dict[str, str]] = None) -> StdioServerParameters:
    """Builds StdioServerParameters targeting claims_eval.mcp_server."""
    merged_env = os.environ.copy()
    repo_src = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    existing_pp = merged_env.get("PYTHONPATH", "")
    merged_env["PYTHONPATH"] = f"{repo_src}{os.pathsep}{existing_pp}" if existing_pp else repo_src
    merged_env["MCP_TRANSPORT"] = "stdio"
    if env_overrides:
        merged_env.update(env_overrides)

    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "claims_eval.mcp_server"],
        env=merged_env,
    )


async def list_tools_stdio(server_params: Optional[StdioServerParameters] = None) -> List[str]:
    """Connects via stdio, performs MCP initialize handshake, and returns tool names."""
    params = server_params or default_stdio_server_params()
    try:
        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                tools_resp = await session.list_tools()
                return [tool.name for tool in tools_resp.tools]
    except MCPClientError:
        raise
    except Exception as exc:
        raise MCPConnectionError(f"Stdio MCP connection failed during list_tools: {exc}") from exc


async def call_tool_stdio(
    tool_name: str,
    arguments: Dict[str, Any],
    server_params: Optional[StdioServerParameters] = None,
) -> Dict[str, Any]:
    """Connects via stdio, validates response payload, and returns parsed JSON dictionary."""
    params = server_params or default_stdio_server_params()
    try:
        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                result = await session.call_tool(tool_name, arguments)
    except Exception as exc:
        raise MCPConnectionError(f"Stdio MCP call failed for tool '{tool_name}': {exc}") from exc

    return parse_tool_result(result)


async def list_tools_sse(
    url: str,
    headers: Optional[Dict[str, str]] = None,
    timeout: float = 10.0,
) -> List[str]:
    """Connects to a remote SSE MCP server (e.g. Cloud Run) and returns available tool names."""
    try:
        async with sse_client(url=url, headers=headers, timeout=timeout) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                tools_resp = await session.list_tools()
                return [tool.name for tool in tools_resp.tools]
    except Exception as exc:
        raise MCPConnectionError(f"SSE MCP connection failed to '{url}': {exc}") from exc


async def call_tool_sse(
    url: str,
    tool_name: str,
    arguments: Dict[str, Any],
    headers: Optional[Dict[str, str]] = None,
    timeout: float = 15.0,
) -> Dict[str, Any]:
    """Calls a remote SSE MCP tool and validates its structured response."""
    try:
        async with sse_client(url=url, headers=headers, timeout=timeout) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                result = await session.call_tool(tool_name, arguments)
    except Exception as exc:
        raise MCPConnectionError(f"SSE MCP call failed for tool '{tool_name}' at '{url}': {exc}") from exc

    return parse_tool_result(result)
