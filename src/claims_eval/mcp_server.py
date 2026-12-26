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
from starlette.requests import Request
from starlette.responses import JSONResponse

from claims_eval.money import calculate_illustrative_payout_cents
from claims_eval.repository import get_default_repository
from claims_eval.retrieval import get_default_retriever
from claims_eval.schemas import IllustrativePayout

SCHEMA_VERSION = "1.0"

mcp = MCPServer("ClaimsEvaluationMCPService")


@mcp.custom_route("/healthz", methods=["GET"])
async def healthz(request: Request) -> JSONResponse:
    """Minimal liveness probe exposing no credentials or backend metadata."""
    _ = request
    return JSONResponse({"status": "ok", "schema_version": SCHEMA_VERSION})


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


@mcp.tool()
def search_demo_policy(
    query: str,
    policy_form: str = "AUTO-STANDARD",
    jurisdiction: Optional[str] = None,
    incident_date: str = "2026-05-12",
    top_k: int = 2,
    backend: Optional[str] = None,
) -> Dict[str, Any]:
    """Retrieve applicable synthetic policy clauses using strict metadata filtering and BM25.

    Args:
        query: Search query covering peril and claim context.
        policy_form: Policy form filter (e.g. 'AUTO-STANDARD').
        jurisdiction: Two-letter state filter (e.g. 'TX', 'OH', 'IL').
        incident_date: Date of loss (YYYY-MM-DD) checked against effective windows.
        top_k: Maximum number of clauses to return.
        backend: Policy store ('local' or 'snowflake'). Defaults to CLAIMS_DEFAULT_BACKEND or 'local'.
    """
    clean_query = (query or "").strip()
    if not clean_query:
        raise ToolError("query must be a non-empty string.")
    if top_k < 1 or top_k > 10:
        raise ToolError("top_k must be between 1 and 10.")

    selected_backend = (backend or os.environ.get("CLAIMS_DEFAULT_BACKEND", "local")).strip().lower()
    if selected_backend not in ("local", "snowflake", "databricks"):
        raise ToolError(f"Unsupported policy backend: '{selected_backend}'.")

    retriever = get_default_retriever(selected_backend)
    results = retriever.search(
        query=clean_query,
        policy_form=policy_form,
        jurisdiction=jurisdiction,
        incident_date=incident_date,
        top_k=top_k,
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "source": "snowflake" if selected_backend == "snowflake" else "local",
        "count": len(results),
        "citations": [r.citation_id for r in results],
        "clauses": [r.model_dump() for r in results],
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
