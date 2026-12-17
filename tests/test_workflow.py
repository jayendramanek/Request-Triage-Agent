"""End-to-end LangGraph workflow tests with mocked LLM and mocked MCP client."""

from __future__ import annotations

from agent.config import Settings
from agent.graph import RequestTriageAgent
from agent.mcp_client import MCPMalformedResponseError
from agent.schemas import PolicyReference
from tests.conftest import (
    FakeStructuredChatModel,
    StubMCPPolicyClient,
    build_rule_based_fake_llm,
)

COI_REF = PolicyReference(
    policy_id="POL-001",
    policy_title="Conflict of Interest Policy",
    source_filename="conflict_of_interest_policy.md",
    relevant_excerpt="[2. Disclosure Expectations] Employees must promptly disclose any situation that may create an actual or perceived conflict of interest before participating in or influencing a related business decision.",
)

CASE_REF = PolicyReference(
    policy_id="POL-002",
    policy_title="Case Management Policy",
    source_filename="case_management_policy.md",
    relevant_excerpt="[Avoiding Duplicate Submissions] Employees who have already reported a concern must not submit a new request simply because they have not yet received an update.",
)

REPORT_REF = PolicyReference(
    policy_id="POL-004",
    policy_title="Reporting Concerns Policy",
    source_filename="reporting_concerns_policy.md",
    relevant_excerpt="[2. How to Submit a New Concern] Employees who observe or suspect a workplace, ethics, or policy violation should submit a new concern through the official Concern Intake Channel (Ethics and Compliance Intake Portal or dedicated Integrity Helpline).",
)


def test_scenario_1_relevant_policy_retrieval() -> None:
    mcp_stub = StubMCPPolicyClient(results=[COI_REF])
    agent = RequestTriageAgent(
        settings=Settings(),
        chat_model=build_rule_based_fake_llm(),
        mcp_client=mcp_stub,  # type: ignore[arg-type]
    )

    resp = agent.triage("What guidance applies to possible conflicts of interest?")
    assert resp.category == "policy_guidance"
    assert resp.extracted_information.policy_topic == "conflicts of interest"
    assert resp.missing_information == []
    assert resp.recommended_action == "provide_policy_guidance"
    assert resp.policy_information_sufficient is True
    assert resp.retrieval_error is None
    assert resp.advisory is True
    assert len(mcp_stub.calls) == 1
    assert resp.policy_references == [COI_REF]


def test_scenario_2_missing_information_skips_mcp() -> None:
    mcp_stub = StubMCPPolicyClient(results=[REPORT_REF])
    agent = RequestTriageAgent(
        settings=Settings(),
        chat_model=build_rule_based_fake_llm(),
        mcp_client=mcp_stub,  # type: ignore[arg-type]
    )

    resp = agent.triage("I want to report something.")
    assert resp.recommended_action == "request_missing_information"
    assert len(resp.missing_information) >= 1
    assert resp.policy_information_sufficient is False
    assert resp.policy_references == []
    assert mcp_stub.calls == []


def test_scenario_3_unsupported_request_empty_policy_results() -> None:
    mcp_stub = StubMCPPolicyClient(results=[])
    agent = RequestTriageAgent(
        settings=Settings(),
        chat_model=build_rule_based_fake_llm(),
        mcp_client=mcp_stub,  # type: ignore[arg-type]
    )

    resp = agent.triage("What is the company's international relocation reimbursement policy?")
    assert resp.category == "policy_guidance"
    assert len(mcp_stub.calls) == 1
    assert resp.policy_references == []
    assert resp.policy_information_sufficient is False
    assert resp.retrieval_error is None
    assert "do not cover" in resp.recommendation.lower() or "no matching guidance" in resp.recommendation.lower()


def test_new_request_complete_information() -> None:
    mcp_stub = StubMCPPolicyClient(results=[COI_REF, REPORT_REF])
    agent = RequestTriageAgent(
        settings=Settings(),
        chat_model=build_rule_based_fake_llm(),
        mcp_client=mcp_stub,  # type: ignore[arg-type]
    )

    resp = agent.triage(
        "I have a concern about a possible conflict of interest involving a procurement decision last week. How can I report it?"
    )
    assert resp.category == "new_request"
    assert resp.extracted_information.concern_description is not None
    assert resp.extracted_information.incident_period == "last week"
    assert resp.recommended_action == "submit_new_request"
    assert resp.policy_information_sufficient is True
    assert len(mcp_stub.calls) == 1


def test_new_request_missing_incident_period_skips_mcp() -> None:
    mcp_stub = StubMCPPolicyClient(results=[REPORT_REF])
    agent = RequestTriageAgent(
        settings=Settings(),
        chat_model=build_rule_based_fake_llm(),
        mcp_client=mcp_stub,  # type: ignore[arg-type]
    )

    resp = agent.triage("I want to report a safety issue in the warehouse.")
    assert resp.category == "new_request"
    assert resp.missing_information == ["incident_period"]
    assert resp.recommended_action == "request_missing_information"
    assert mcp_stub.calls == []


def test_new_request_missing_concern_description_skips_mcp() -> None:
    mcp_stub = StubMCPPolicyClient(results=[REPORT_REF])
    agent = RequestTriageAgent(
        settings=Settings(),
        chat_model=build_rule_based_fake_llm(),
        mcp_client=mcp_stub,  # type: ignore[arg-type]
    )

    resp = agent.triage("I want to report that something happened last Tuesday.")
    assert resp.category == "new_request"
    assert "concern_description" in resp.missing_information
    assert resp.recommended_action == "request_missing_information"
    assert mcp_stub.calls == []


def test_existing_case_with_reference_only() -> None:
    mcp_stub = StubMCPPolicyClient(results=[CASE_REF])
    agent = RequestTriageAgent(
        settings=Settings(),
        chat_model=build_rule_based_fake_llm(),
        mcp_client=mcp_stub,  # type: ignore[arg-type]
    )

    resp = agent.triage("I want to follow up on CASE-2026-0198.")
    assert resp.category == "existing_case_follow_up"
    assert resp.extracted_information.case_reference == "CASE-2026-0198"
    assert resp.recommended_action == "follow_up_existing_case"
    assert resp.policy_information_sufficient is True
    assert len(mcp_stub.calls) == 1


def test_existing_case_with_submission_period_only() -> None:
    mcp_stub = StubMCPPolicyClient(results=[CASE_REF, COI_REF])
    agent = RequestTriageAgent(
        settings=Settings(),
        chat_model=build_rule_based_fake_llm(),
        mcp_client=mcp_stub,  # type: ignore[arg-type]
    )

    resp = agent.triage(
        "I reported a possible conflict of interest two weeks ago, but I have not received an update. Should I submit a new request?"
    )
    assert resp.category == "existing_case_follow_up"
    assert resp.extracted_information.submission_period == "two weeks ago"
    assert resp.missing_information == []
    assert resp.recommended_action == "follow_up_existing_case"
    assert len(resp.policy_references) == 2
    assert len(mcp_stub.calls) == 1


def test_existing_case_missing_both_identifiers_skips_mcp() -> None:
    mcp_stub = StubMCPPolicyClient(results=[CASE_REF])
    agent = RequestTriageAgent(
        settings=Settings(),
        chat_model=build_rule_based_fake_llm(),
        mcp_client=mcp_stub,  # type: ignore[arg-type]
    )

    resp = agent.triage("I want to follow up on my case.")
    assert resp.category == "existing_case_follow_up"
    assert resp.missing_information == ["case_reference or submission_period"]
    assert resp.recommended_action == "request_missing_information"
    assert mcp_stub.calls == []


def test_unclear_request_skips_mcp() -> None:
    mcp_stub = StubMCPPolicyClient(results=[COI_REF])
    agent = RequestTriageAgent(
        settings=Settings(),
        chat_model=build_rule_based_fake_llm(),
        mcp_client=mcp_stub,  # type: ignore[arg-type]
    )

    resp = agent.triage("I need some help with a workplace matter.")
    assert resp.category == "other_or_unclear"
    assert resp.recommended_action == "request_missing_information"
    assert resp.policy_references == []
    assert mcp_stub.calls == []


def test_insufficient_policy_evidence_recommends_human_review() -> None:
    mcp_stub = StubMCPPolicyClient(results=[COI_REF])
    agent = RequestTriageAgent(
        settings=Settings(),
        chat_model=build_rule_based_fake_llm(evidence_sufficient_override=False),
        mcp_client=mcp_stub,  # type: ignore[arg-type]
    )

    resp = agent.triage("What guidance applies to possible conflicts of interest?")
    assert resp.policy_references == [COI_REF]
    assert resp.policy_information_sufficient is False
    assert "human reviewer" in resp.recommendation.lower()


def test_malformed_llm_output_returns_graceful_response() -> None:
    bad_llm = FakeStructuredChatModel(responder=lambda _schema, _msgs: {"bad": "payload"})
    mcp_stub = StubMCPPolicyClient(results=[COI_REF])
    agent = RequestTriageAgent(
        settings=Settings(),
        chat_model=bad_llm,
        mcp_client=mcp_stub,  # type: ignore[arg-type]
    )

    resp = agent.triage("What guidance applies to possible conflicts of interest?")
    assert resp.category == "other_or_unclear"
    assert resp.recommended_action == "request_missing_information"
    assert resp.policy_information_sufficient is False
    assert resp.advisory is True
    assert mcp_stub.calls == []


def test_malformed_mcp_output_populates_retrieval_error() -> None:
    mcp_stub = StubMCPPolicyClient(
        error=MCPMalformedResponseError("MCP search_policy returned invalid JSON")
    )
    agent = RequestTriageAgent(
        settings=Settings(),
        chat_model=build_rule_based_fake_llm(),
        mcp_client=mcp_stub,  # type: ignore[arg-type]
    )

    resp = agent.triage("What guidance applies to possible conflicts of interest?")
    assert resp.policy_references == []
    assert resp.policy_information_sufficient is False
    assert resp.retrieval_error is not None
    assert "invalid JSON" in resp.retrieval_error
