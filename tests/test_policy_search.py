"""Unit tests for the hybrid policy retriever and MCP search_policy tool."""

from __future__ import annotations

from mcp_server.policy_search import HybridPolicyRetriever
from mcp_server.server import search_policy


def test_relevant_conflict_of_interest_policy_retrieval() -> None:
    retriever = HybridPolicyRetriever()
    results = retriever.search(
        query="What guidance applies to possible conflicts of interest?",
        category="policy_guidance",
    )
    assert len(results) >= 1
    top = results[0]
    assert top["policy_id"] == "POL-001"
    assert top["policy_title"] == "Conflict of Interest Policy"
    assert top["source_filename"] == "conflict_of_interest_policy.md"
    assert len(top["relevant_excerpt"]) > 20


def test_existing_case_follow_up_retrieves_case_management_policy() -> None:
    retriever = HybridPolicyRetriever()
    results = retriever.search(
        query="I submitted a concern two weeks ago and haven't received an update. Should I submit a new request?",
        category="existing_case_follow_up",
    )
    assert len(results) >= 1
    policy_ids = {item["policy_id"] for item in results}
    assert "POL-002" in policy_ids


def test_multiple_matching_policies_returned() -> None:
    retriever = HybridPolicyRetriever()
    results = retriever.search(
        query="How do I submit a new conflict of interest concern and what human review process applies?",
        category="new_request",
        max_results=3,
    )
    assert len(results) >= 2
    policy_ids = {item["policy_id"] for item in results}
    assert "POL-001" in policy_ids
    assert "POL-004" in policy_ids


def test_unsupported_request_returns_controlled_empty_result() -> None:
    retriever = HybridPolicyRetriever()
    results = retriever.search(
        query="What is the company's international relocation reimbursement policy?",
        category="policy_guidance",
    )
    assert results == []


def test_unsupported_parental_leave_returns_empty_result() -> None:
    retriever = HybridPolicyRetriever()
    results = retriever.search(
        query="How many days of parental leave do employees get?",
        category="policy_guidance",
    )
    assert results == []


def test_paraphrased_retaliation_and_confidentiality_query() -> None:
    retriever = HybridPolicyRetriever()
    results = retriever.search(
        query="Will I be penalized or fired if I speak up about misconduct privately?",
        category="policy_guidance",
    )
    assert len(results) >= 1
    assert any(item["policy_id"] == "POL-004" for item in results)


def test_paraphrased_conflict_of_interest_supplier_query() -> None:
    retriever = HybridPolicyRetriever()
    results = retriever.search(
        query="My supervisor has a side business with a supplier, do I need to declare it?",
        category="policy_guidance",
    )
    assert len(results) >= 1
    assert results[0]["policy_id"] == "POL-001"


def test_paraphrased_duplicate_ticket_query() -> None:
    retriever = HybridPolicyRetriever()
    results = retriever.search(
        query="I opened a ticket two weeks ago and got no reply, should I file a second one?",
        category="existing_case_follow_up",
    )
    assert len(results) >= 1
    assert results[0]["policy_id"] == "POL-002"


def test_paraphrased_human_escalation_query() -> None:
    retriever = HybridPolicyRetriever()
    results = retriever.search(
        query="When do HR or compliance specialists step in to review an ambiguous inquiry?",
        category="policy_guidance",
    )
    assert len(results) >= 1
    assert any(item["policy_id"] == "POL-003" for item in results)


def test_mcp_tool_handles_invalid_or_empty_query_gracefully() -> None:
    payload = search_policy(query="   ", category="policy_guidance")
    assert payload["results"] == []
    assert payload["total_matches"] == 0
