"""Tests for request classification and LLM error handling."""

from __future__ import annotations

import pytest

from agent.classifier import classify_user_request
from agent.extractor import extract_request_information
from agent.llm import LLMInvocationError
from tests.conftest import FakeStructuredChatModel, build_rule_based_fake_llm


def test_classify_new_request() -> None:
    llm = build_rule_based_fake_llm()
    result = classify_user_request(
        "I have a concern about a possible conflict of interest involving a procurement decision last week. How can I report it?",
        llm,
    )
    assert result.category == "new_request"


def test_classify_existing_case_follow_up() -> None:
    llm = build_rule_based_fake_llm()
    result = classify_user_request(
        "I submitted a concern approximately two weeks ago but haven't received an update.",
        llm,
    )
    assert result.category == "existing_case_follow_up"


def test_classify_policy_guidance() -> None:
    llm = build_rule_based_fake_llm()
    result = classify_user_request(
        "What guidance applies to possible conflicts of interest?",
        llm,
    )
    assert result.category == "policy_guidance"


def test_classify_other_or_unclear() -> None:
    llm = build_rule_based_fake_llm()
    result = classify_user_request(
        "I need some help with a workplace matter.",
        llm,
    )
    assert result.category == "other_or_unclear"
    assert result.clarification_needed is not None


def test_malformed_llm_output_raises_invocation_error() -> None:
    bad_llm = FakeStructuredChatModel(responder=lambda _schema, _msgs: "not-a-valid-object")
    with pytest.raises(LLMInvocationError):
        classify_user_request("What is the policy?", bad_llm)

    with pytest.raises(LLMInvocationError):
        extract_request_information("What is the policy?", "policy_guidance", bad_llm)


def test_llm_connection_failure_raises_invocation_error() -> None:
    def _boom(_schema, _msgs):
        raise ConnectionError("Ollama daemon unreachable on localhost:11434")

    broken_llm = FakeStructuredChatModel(responder=_boom)
    with pytest.raises(LLMInvocationError, match="ConnectionError"):
        classify_user_request("What guidance applies?", broken_llm)
