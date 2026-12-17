"""Standalone MCP STDIO server exposing the search_policy tool."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

from mcp_server.policy_search import HybridPolicyRetriever

# Configure logging to stderr so stdout remains clean for MCP STDIO JSON-RPC frames.
logging.basicConfig(
    level=getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger(__name__)

mcp = MCPServer("request-triage-policy-server")

_retriever: HybridPolicyRetriever | None = None


def get_retriever() -> HybridPolicyRetriever:
    """Lazily initialize and cache the HybridPolicyRetriever."""
    global _retriever
    if _retriever is None:
        policies_dir_env = os.getenv("POLICIES_DIR", "").strip()
        policies_dir = Path(policies_dir_env) if policies_dir_env else None
        _retriever = HybridPolicyRetriever(policies_dir=policies_dir)
    return _retriever


@mcp.tool()
def search_policy(query: str, category: str = "") -> dict[str, Any]:
    """Search synthetic workplace policy documents for guidance matching a request.

    Args:
        query: Natural-language search query describing the concern, follow-up, or policy topic.
        category: Optional request category (new_request, existing_case_follow_up, policy_guidance).

    Returns:
        Structured dictionary with `results` (list of matching policy excerpts) and metadata.
    """
    if not isinstance(query, str) or not query.strip():
        logger.warning("search_policy called with invalid or empty query: %r", query)
        return {
            "results": [],
            "total_matches": 0,
            "query": "",
            "category": category if isinstance(category, str) else "",
            "message": "Invalid or empty query; returning controlled empty result.",
        }

    safe_category = category.strip() if isinstance(category, str) else ""
    max_results = int(os.getenv("MCP_MAX_RESULTS", "3"))

    try:
        retriever = get_retriever()
        results = retriever.search(
            query=query.strip(),
            category=safe_category,
            max_results=max_results,
        )
        logger.info(
            "search_policy query=%r category=%r returned %d match(es)",
            query.strip(),
            safe_category,
            len(results),
        )
        return {
            "results": results,
            "total_matches": len(results),
            "query": query.strip(),
            "category": safe_category,
            "message": "Matches found." if results else "No relevant synthetic policy found.",
        }
    except Exception as exc:
        logger.exception("Policy retrieval failed inside MCP search_policy tool.")
        raise RuntimeError(f"Policy search execution failed: {exc}") from exc


def main() -> None:
    """Run the MCP server over STDIO transport."""
    logger.info("Starting Request Triage Policy MCP server (STDIO transport)...")
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
