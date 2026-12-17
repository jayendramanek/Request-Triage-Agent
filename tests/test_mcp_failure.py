"""Tests for MCP unavailability, connection failure, tool errors, and malformed payloads."""

from __future__ import annotations

from dataclasses import replace

import pytest

from agent.config import load_settings
from agent.graph import RequestTriageAgent
from agent.mcp_client import (
    MCPConnectionError,
    MCPMalformedResponseError,
    MCPPolicyClient,
    MCPToolExecutionError,
    _parse_tool_payload,
)
from tests.conftest import StubMCPPolicyClient, build_rule_based_fake_llm


def test_scenario_4_mcp_tool_failure_handled_gracefully() -> None:
    mcp_stub = StubMCPPolicyClient(
        error=MCPToolExecutionError("Simulated MCP search_policy execution failure")
    )
    agent = RequestTriageAgent(
        settings=load_settings(),
        chat_model=build_rule_based_fake_llm(),
        mcp_client=mcp_stub,  # type: ignore[arg-type]
    )

    resp = agent.triage("What does the conflict of interest policy say?")
    assert resp.category == "policy_guidance"
    assert resp.policy_references == []
    assert resp.policy_information_sufficient is False
    assert resp.retrieval_error is not None
    assert "execution failure" in resp.retrieval_error
    assert resp.advisory is True


def test_mcp_client_connection_failure_real_subprocess_error() -> None:
    base = load_settings()
    broken_settings = replace(
        base,
        mcp_server_command="nonexistent_mcp_binary_command_xyz",
        mcp_server_args=[],
        mcp_request_timeout_seconds=5.0,
    )
    agent = RequestTriageAgent(
        settings=broken_settings,
        chat_model=build_rule_based_fake_llm(),
        mcp_client=MCPPolicyClient(broken_settings),
    )

    resp = agent.triage("What does the conflict of interest policy say?")
    assert resp.policy_references == []
    assert resp.policy_information_sufficient is False
    assert resp.retrieval_error is not None
    assert "MCP" in resp.retrieval_error or "Failed" in resp.retrieval_error


def test_parse_malformed_mcp_payload_raises_error() -> None:
    class _FakeResult:
        isError = False
        structuredContent = None

        class _TextItem:
            text = "{not valid json"

        content = [_TextItem()]

    with pytest.raises(MCPMalformedResponseError):
        _parse_tool_payload(_FakeResult())


def test_parse_mcp_is_error_raises_tool_execution_error() -> None:
    class _ErrorResult:
        isError = True
        structuredContent = None

        class _TextItem:
            text = "Database unavailable"

        content = [_TextItem()]

    with pytest.raises(MCPToolExecutionError, match="Database unavailable"):
        _parse_tool_payload(_ErrorResult())


def test_mcp_connection_error_propagates_cleanly_on_direct_client_call() -> None:
    base = load_settings()
    broken_settings = replace(
        base,
        mcp_server_command="nonexistent_mcp_binary_command_xyz",
        mcp_server_args=[],
        mcp_request_timeout_seconds=5.0,
    )
    client = MCPPolicyClient(broken_settings)
    with pytest.raises(MCPConnectionError):
        client.search_policy_sync("conflict of interest", "policy_guidance")
