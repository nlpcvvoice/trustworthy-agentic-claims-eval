"""
Anthropic MCP 2.x Server for Claims Evaluation Workbench.
Wraps domain repository queries (Local, Snowflake, Databricks) and deterministic
integer-cent payout calculations without duplicating business logic.
"""

import asyncio
import os
import sys
from typing import Any, Dict, Optional

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from claims_eval.money import calculate_illustrative_payout_cents
from claims_eval.repository import get_default_repository
from claims_eval.schemas import IllustrativePayout

SCHEMA_VERSION = "1.0"

mcp = MCPServer("ClaimsEvaluationMCPService")


@mcp.tool()
def get_claim_details(case_id: str, backend: Optional[str] = None) -> Dict[str, Any]:
    """Retrieve a structured claim record by case ID from the configured repository backend.

    Args:
        case_id: Unique claim identifier (e.g., 'CASE-001', 'CLM-FRAUD-0001', 'CLM-2026-001').
        backend: Data backend ('local', 'snowflake', or 'databricks'). Defaults to CLAIMS_DEFAULT_BACKEND or 'local'.
    """
    clean_id = (case_id or "").strip().upper()
    if not clean_id:
        raise ToolError("case_id must be a non-empty string.")

    selected_backend = (backend or os.environ.get("CLAIMS_DEFAULT_BACKEND", "local")).strip().lower()
    try:
        repo = get_default_repository(selected_backend)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    try:
        record = repo.get_claim(clean_id)
    finally:
        if hasattr(repo, "close"):
            repo.close()

    if not record:
        return {
            "schema_version": SCHEMA_VERSION,
            "source": selected_backend,
            "found": False,
            "claim": None,
            "error": f"Claim '{clean_id}' not found in '{selected_backend}' repository.",
        }

    return {
        "schema_version": SCHEMA_VERSION,
        "source": selected_backend,
        "found": True,
        "claim": record.model_dump(),
        "error": None,
    }


@mcp.tool()
def calculate_payout(
    loss_cents: int,
    deductible_cents: int,
    cap_cents: int = 5000000,
) -> Dict[str, Any]:
    """Calculate illustrative net payout using deterministic integer-cent domain logic.

    Args:
        loss_cents: Gross loss amount in non-negative integer cents.
        deductible_cents: Policy deductible in non-negative integer cents.
        cap_cents: Maximum coverage limit in non-negative integer cents.
    """
    if loss_cents < 0 or deductible_cents < 0 or cap_cents < 0:
        raise ToolError("All monetary cent inputs must be non-negative integers.")

    payout_dict = calculate_illustrative_payout_cents(loss_cents, deductible_cents, cap_cents)
    validated = IllustrativePayout(**payout_dict)
    return {
        "schema_version": SCHEMA_VERSION,
        "source": "deterministic_money_engine",
        "calculation": validated.model_dump(),
    }


def main() -> None:
    """Entrypoint supporting stdio (default) and SSE (Cloud Run) transports."""
    transport = os.environ.get("MCP_TRANSPORT", "stdio").strip().lower()
    port = int(os.environ.get("PORT", "8080"))

    if transport == "sse":
        print(f"[MCP Server] Starting SSE transport on 0.0.0.0:{port}", file=sys.stderr)
        asyncio.run(mcp.run_sse_async(host="0.0.0.0", port=port))
    elif transport == "stdio":
        print("[MCP Server] Starting stdio transport", file=sys.stderr)
        mcp.run(transport="stdio")
    else:
        raise ValueError(f"Unsupported MCP_TRANSPORT: '{transport}'. Expected 'stdio' or 'sse'.")


if __name__ == "__main__":
    main()
