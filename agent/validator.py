"""Deterministic business validation rules for triaged employee requests."""

from __future__ import annotations

import re
from typing import Any

from agent.schemas import ExtractedInformation, RequestCategory, ValidationResult

_PLACEHOLDER_VALUES = frozenset(
    {
        "something",
        "anything",
        "none",
        "null",
        "n/a",
        "na",
        "unknown",
        "unspecified",
        "something happened",
        "something concerning happened",
        "something concerning",
        "an issue",
        "a matter",
        "a workplace matter",
    }
)
_VAGUE_CONCERN_RE = re.compile(
    r"^(something|anything)(\s+concerning)?(\s+happened)?\.?$",
    re.IGNORECASE,
)


def _has_meaningful_value(value: str | None) -> bool:
    """Return True if a string field contains concrete, non-placeholder text."""
    if value is None:
        return False
    cleaned = value.strip()
    if not cleaned:
        return False
    if cleaned.lower() in _PLACEHOLDER_VALUES:
        return False
    return not _VAGUE_CONCERN_RE.match(cleaned)


def validate_request(
    category: RequestCategory,
    extracted_information: ExtractedInformation | dict[str, Any],
    clarification_needed: str | None = None,
) -> ValidationResult:
    """Enforce deterministic category-specific mandatory information rules.

    Args:
        category: Classified request category.
        extracted_information: ExtractedInformation model or compatible dict.
        clarification_needed: Optional clarification hint from classification/extraction.

    Returns:
        ValidationResult indicating whether required info is present and what is missing.
    """
    info = (
        extracted_information
        if isinstance(extracted_information, ExtractedInformation)
        else ExtractedInformation.model_validate(extracted_information)
    )

    if category == "new_request":
        missing: list[str] = []
        if not _has_meaningful_value(info.concern_description):
            missing.append("concern_description")
        if not _has_meaningful_value(info.incident_period):
            missing.append("incident_period")

        if missing:
            readable = ", ".join(missing)
            return ValidationResult(
                is_valid=False,
                missing_information=missing,
                clarification_message=(
                    "To triage a new concern, both a description of the concern "
                    "(concern_description) and an approximate incident date or period "
                    f"(incident_period) are required. Missing: {readable}."
                ),
            )
        return ValidationResult(is_valid=True)

    if category == "existing_case_follow_up":
        has_ref = _has_meaningful_value(info.case_reference)
        has_period = _has_meaningful_value(info.submission_period)
        if not (has_ref or has_period):
            return ValidationResult(
                is_valid=False,
                missing_information=["case_reference or submission_period"],
                clarification_message=(
                    "To follow up on an existing case, please provide at least one of: "
                    "your existing case/reference number (case_reference) or the approximate "
                    "date/period when the original concern was submitted (submission_period)."
                ),
            )
        return ValidationResult(is_valid=True)

    if category == "policy_guidance":
        if not _has_meaningful_value(info.policy_topic):
            return ValidationResult(
                is_valid=False,
                missing_information=["policy_topic"],
                clarification_message=(
                    "Please specify the policy topic or question you need guidance on "
                    "(policy_topic) so relevant policies can be searched."
                ),
            )
        return ValidationResult(is_valid=True)

    # other_or_unclear: always require clarification and skip policy search
    detail = (
        clarification_needed.strip()
        if clarification_needed and clarification_needed.strip()
        else (
            "Please clarify whether you want to report a new concern, follow up on an "
            "existing case, or ask a general workplace policy question, and include key details."
        )
    )
    return ValidationResult(
        is_valid=False,
        missing_information=["clarification_of_request"],
        clarification_message=detail,
    )
