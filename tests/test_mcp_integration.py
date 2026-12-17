"""Real local MCP STDIO client-server integration tests (no external LLM API)."""

from __future__ import annotations

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from agent.config import PROJECT_ROOT, load_settings
from agent.graph import RequestTriageAgent
from agent.mcp_client import MCPPolicyClient
from tests.conftest import build_rule_based_fake_llm


@pytest.mark.asyncio
async def test_mcp_server_exposes_only_search_policy_tool() -> None:
    settings = load_settings()
    client = MCPPolicyClient(settings)
    params: StdioServerParameters = client._build_server_params()

    async with stdio_client(params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            tools_result = await session.list_tools()
            tool_names = [tool.name for tool in tools_result.tools]
            assert tool_names == ["search_policy"]


@pytest.mark.asyncio
async def test_real_mcp_client_server_policy_search() -> None:
    settings = load_settings()
    client = MCPPolicyClient(settings)

    coi_refs = await client.search_policy(
        query="What guidance applies to possible conflicts of interest?",
        category="policy_guidance",
    )
    assert len(coi_refs) >= 1
    assert any(ref.policy_id == "POL-001" for ref in coi_refs)
    assert all(ref.source_filename.endswith(".md") for ref in coi_refs)

    empty_refs = await client.search_policy(
        query="What is the company's international relocation reimbursement policy?",
        category="policy_guidance",
    )
    assert empty_refs == []


def test_end_to_end_agent_with_real_mcp_server() -> None:
    settings = load_settings()
    settings_dict = {**settings.__dict__, "policies_dir": PROJECT_ROOT / "policies"}
    from dataclasses import replace

    real_settings = replace(settings, policies_dir=settings_dict["policies_dir"])
    agent = RequestTriageAgent(
        settings=real_settings,
        chat_model=build_rule_based_fake_llm(),
        mcp_client=MCPPolicyClient(real_settings),
    )

    # Relevant policy retrieval via real MCP STDIO server
    resp_valid = agent.triage("What guidance applies to possible conflicts of interest?")
    assert resp_valid.category == "policy_guidance"
    assert resp_valid.recommended_action == "provide_policy_guidance"
    assert resp_valid.policy_information_sufficient is True
    assert resp_valid.retrieval_error is None
    assert any(ref.policy_id == "POL-001" for ref in resp_valid.policy_references)

    # Unsupported request via real MCP STDIO server -> controlled empty result
    resp_unsupported = agent.triage(
        "What is the company's international relocation reimbursement policy?"
    )
    assert resp_unsupported.category == "policy_guidance"
    assert resp_unsupported.policy_references == []
    assert resp_unsupported.policy_information_sufficient is False
    assert resp_unsupported.retrieval_error is None
