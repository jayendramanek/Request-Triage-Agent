"""Real MCP STDIO client for calling the search_policy tool."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import logging
import os
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pydantic import ValidationError

from agent.config import PROJECT_ROOT, Settings
from agent.schemas import PolicyReference

logger = logging.getLogger(__name__)


class MCPClientError(RuntimeError):
    """Base error for MCP policy retrieval failures."""


class MCPConnectionError(MCPClientError):
    """Raised when connecting to or starting the MCP server fails."""


class MCPToolExecutionError(MCPClientError):
    """Raised when the MCP search_policy tool fails or returns an error status."""


class MCPMalformedResponseError(MCPClientError):
    """Raised when the MCP tool returns an unparseable or invalid payload."""


def _parse_tool_payload(call_result: Any) -> list[PolicyReference]:
    """Parse and validate MCP CallToolResult into PolicyReference objects."""
    if getattr(call_result, "isError", False):
        error_text = _extract_text_from_result(call_result) or "MCP tool returned an error."
        raise MCPToolExecutionError(error_text)

    payload: Any = getattr(call_result, "structuredContent", None)
    if payload is None:
        raw_text = _extract_text_from_result(call_result)
        if not raw_text:
            raise MCPMalformedResponseError("MCP search_policy tool returned an empty response body.")
        try:
            payload = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise MCPMalformedResponseError(
                f"MCP search_policy returned invalid JSON: {exc}"
            ) from exc

    if not isinstance(payload, dict) or "results" not in payload:
        raise MCPMalformedResponseError(
            "MCP search_policy payload must be a JSON object containing a 'results' list."
        )

    raw_results = payload["results"]
    if not isinstance(raw_results, list):
        raise MCPMalformedResponseError("MCP search_policy 'results' field must be a list.")

    references: list[PolicyReference] = []
    for item in raw_results:
        try:
            references.append(PolicyReference.model_validate(item))
        except ValidationError as exc:
            raise MCPMalformedResponseError(
                f"Malformed policy reference in MCP response: {exc}"
            ) from exc

    return references


def _extract_text_from_result(call_result: Any) -> str:
    """Extract concatenated text content from an MCP CallToolResult."""
    content_items = getattr(call_result, "content", None) or []
    parts: list[str] = []
    for item in content_items:
        text = getattr(item, "text", None)
        if isinstance(text, str) and text.strip():
            parts.append(text.strip())
    return "\n".join(parts)


class MCPPolicyClient:
    """Async and sync-safe client for invoking `search_policy` on the MCP server."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def _build_server_params(self) -> StdioServerParameters:
        env = os.environ.copy()
        env["POLICIES_DIR"] = str(self.settings.policies_dir)
        env["MCP_MAX_RESULTS"] = str(self.settings.mcp_max_results)
        env["LOG_LEVEL"] = self.settings.log_level
        # Ensure project root is on PYTHONPATH so `-m mcp_server.server` resolves reliably.
        existing_pp = env.get("PYTHONPATH", "")
        root_str = str(PROJECT_ROOT)
        env["PYTHONPATH"] = f"{root_str}{os.pathsep}{existing_pp}" if existing_pp else root_str

        return StdioServerParameters(
            command=self.settings.mcp_server_command,
            args=self.settings.mcp_server_args,
            env=env,
            cwd=str(PROJECT_ROOT),
        )

    async def search_policy(self, query: str, category: str = "") -> list[PolicyReference]:
        """Connect to the MCP server over STDIO, invoke `search_policy`, and close cleanly."""
        server_params = self._build_server_params()
        timeout = self.settings.mcp_request_timeout_seconds

        async def _run_session() -> list[PolicyReference]:
            try:
                async with stdio_client(server_params) as (read_stream, write_stream):
                    async with ClientSession(read_stream, write_stream) as session:
                        await session.initialize()
                        result = await session.call_tool(
                            "search_policy",
                            arguments={"query": query, "category": category},
                        )
                        return _parse_tool_payload(result)
            except MCPClientError:
                raise
            except Exception as exc:
                logger.error("MCP STDIO connection/session error (%s): %s", type(exc).__name__, exc)
                raise MCPConnectionError(
                    f"Failed to communicate with MCP policy server: {type(exc).__name__}: {exc}"
                ) from exc

        try:
            return await asyncio.wait_for(_run_session(), timeout=timeout)
        except TimeoutError as exc:
            logger.error("MCP search_policy timed out after %.1fs", timeout)
            raise MCPConnectionError(
                f"MCP policy search timed out after {timeout:.1f} seconds."
            ) from exc

    def search_policy_sync(self, query: str, category: str = "") -> list[PolicyReference]:
        """Synchronous wrapper safe whether or not an asyncio event loop is already running."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.search_policy(query=query, category=category))

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(asyncio.run, self.search_policy(query=query, category=category))
            try:
                return future.result(timeout=self.settings.mcp_request_timeout_seconds + 2.0)
            except concurrent.futures.TimeoutError as exc:
                raise MCPConnectionError(
                    f"MCP policy search timed out after {self.settings.mcp_request_timeout_seconds:.1f} seconds."
                ) from exc
