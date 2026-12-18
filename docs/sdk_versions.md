# SDK Versions & Verified Import Paths (D2-A)

Verified in local Python 3.10 virtual environment (`Venv`).

## 1. Core Dependencies

| Package | Verified Version | Purpose |
| :--- | :--- | :--- |
| `mcp` | `2.3.0` | Official Anthropic Model Context Protocol SDK (`stdio` & `sse` transports) |
| `pydantic` | `2.14.4` | Strict schema validation, constraints, and JSON Schema generation |
| `langgraph` | `1.2.24` | Controlled `StateGraph` orchestration and conditional routing |
| `langchain-openai` | `1.7.4` | OpenAI-compatible `ChatOpenAI` client for BYOK endpoints |
| `langfuse` | `4.18.0` | Self-hosted LLMOps observability and LangGraph callback tracing |
| `ragas` | `0.4.4` | RAG quality evaluation (`Faithfulness`, `ContextPrecisionWithoutReference`) |
| `deepeval` | `4.3.7` | Trajectory & criteria assertions (`ToolCorrectnessMetric`, `GEval`) |
| `pytest` | `9.2.0` | Evaluation and unit test execution (`pytest-asyncio 1.5.0`) |
| `snowflake-connector-python` | `4.8.0` | Snowflake Data Cloud repository connector |
| `databricks-sql-connector` | `4.9.0` | Databricks Lakehouse SQL connector |
| `starlette` / `uvicorn` | `1.7.0` / `0.54.0` | ASGI server stack backing MCP SSE endpoints on Cloud Run |

## 2. Verified `mcp 2.3.0` & `langfuse 4.18.0` Import Paths & Rules

- **Langfuse Callback (`langfuse 4.18.0`)**:
  - Import: `from langfuse.langchain import CallbackHandler` (requires `langchain` installed alongside `langgraph`).
  - Initialization: Initialize `Langfuse(public_key=..., secret_key=..., host=...)` or populate `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST` env vars before instantiating `CallbackHandler()`. Call `langfuse.flush()` at workflow end so spans are transmitted immediately.

- **Server Class**: `from mcp.server.mcpserver import MCPServer`
  - Note: In `mcp 2.3.0`, `MCPServer` replaces legacy `FastMCP`.
  - Local testing transport: `mcp.run(transport="stdio")`
  - Cloud Run SSE transport: `await mcp.run_sse_async(host="0.0.0.0", port=port)` or Starlette mount via `mcp.sse_app(...)`.
- **Client Session & Transports**:
  - `from mcp import ClientSession, StdioServerParameters`
  - `from mcp.client.stdio import stdio_client`
  - `from mcp.client.sse import sse_client`

## 3. Stdio Stream Isolation Contract

- **Stream Isolation**:
  - **`stdout`** is reserved exclusively for JSON-RPC 2.0 protocol frames in `stdio` mode.
  - **`stderr`** must be used for all diagnostic logs and startup banners (`print(..., file=sys.stderr)`), preventing protocol frame corruption.
- **Error Handling & `anyio` TaskGroup Behavior (`mcp 2.3.0`)**:
  - `CallToolResult` exposes snake_case `result.is_error` (not camelCase `isError`) in `mcp 2.3.0`.
  - Parse `CallToolResult` **outside** the `async with stdio_client(...)` / `sse_client(...)` context block so `anyio` TaskGroup cleanup does not wrap application-level `MCPToolExecutionError` / `MCPProtocolResponseError` inside `ExceptionGroup`.
