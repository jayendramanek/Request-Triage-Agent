"""Deterministic business rule validation tests."""

from __future__ import annotations

from agent.schemas import ExtractedInformation
from agent.validator import validate_request


def test_new_request_complete_information() -> None:
    result = validate_request(
        "new_request",
        ExtractedInformation(
            concern_description="Possible conflict of interest involving a procurement decision",
            incident_period="last week",
        ),
    )
    assert result.is_valid is True
    assert result.missing_information == []


def test_new_request_missing_incident_period() -> None:
    result = validate_request(
        "new_request",
        ExtractedInformation(
            concern_description="Safety issue in the warehouse",
            incident_period=None,
        ),
    )
    assert result.is_valid is False
    assert result.missing_information == ["incident_period"]


def test_new_request_missing_concern_description() -> None:
    result = validate_request(
        "new_request",
        ExtractedInformation(
            concern_description=None,
            incident_period="last Tuesday",
        ),
    )
    assert result.is_valid is False
    assert result.missing_information == ["concern_description"]


def test_new_request_rejects_placeholder_concern_description() -> None:
    result = validate_request(
        "new_request",
        ExtractedInformation(
            concern_description="something",
            incident_period=None,
        ),
    )
    assert result.is_valid is False
    assert "concern_description" in result.missing_information
    assert "incident_period" in result.missing_information


def test_existing_case_with_reference_number_only() -> None:
    result = validate_request(
        "existing_case_follow_up",
        ExtractedInformation(case_reference="CASE-2026-0198", submission_period=None),
    )
    assert result.is_valid is True
    assert result.missing_information == []


def test_existing_case_with_submission_period_only() -> None:
    result = validate_request(
        "existing_case_follow_up",
        ExtractedInformation(case_reference=None, submission_period="two weeks ago"),
    )
    assert result.is_valid is True
    assert result.missing_information == []


def test_existing_case_with_neither_field() -> None:
    result = validate_request(
        "existing_case_follow_up",
        ExtractedInformation(case_reference=None, submission_period=None),
    )
    assert result.is_valid is False
    assert result.missing_information == ["case_reference or submission_period"]


def test_policy_guidance_with_identifiable_topic() -> None:
    result = validate_request(
        "policy_guidance",
        ExtractedInformation(policy_topic="conflicts of interest"),
    )
    assert result.is_valid is True


def test_policy_guidance_missing_topic() -> None:
    result = validate_request(
        "policy_guidance",
        ExtractedInformation(policy_topic=None),
    )
    assert result.is_valid is False
    assert result.missing_information == ["policy_topic"]


def test_other_or_unclear_always_invalid() -> None:
    result = validate_request(
        "other_or_unclear",
        ExtractedInformation(),
        clarification_needed="Specify whether you want to submit a concern or ask a policy question.",
    )
    assert result.is_valid is False
    assert result.missing_information == ["clarification_of_request"]
    assert "Specify" in (result.clarification_message or "")
