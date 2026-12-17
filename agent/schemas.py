"""Pydantic v2 schemas for the Request Triage Agent."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

RequestCategory = Literal[
    "new_request",
    "existing_case_follow_up",
    "policy_guidance",
    "other_or_unclear",
]

RecommendedAction = Literal[
    "provide_policy_guidance",
    "request_missing_information",
    "follow_up_existing_case",
    "submit_new_request",
]


class ExtractedInformation(BaseModel):
    """Structured information extracted from an employee request."""

    model_config = ConfigDict(str_strip_whitespace=True)

    concern_description: str | None = Field(
        default=None,
        description="Summary of the new concern being reported, or null if not provided.",
    )
    incident_period: str | None = Field(
        default=None,
        description="Approximate date or period when the incident occurred, or null if not provided.",
    )
    case_reference: str | None = Field(
        default=None,
        description="Existing case or reference number if provided, or null.",
    )
    submission_period: str | None = Field(
        default=None,
        description="Approximate date or period when an existing concern was submitted, or null.",
    )
    policy_topic: str | None = Field(
        default=None,
        description="Clearly identifiable policy topic or question, or null if unclear.",
    )


class ClassificationOutput(BaseModel):
    """Structured LLM output for request classification."""

    model_config = ConfigDict(str_strip_whitespace=True)

    category: RequestCategory
    clarification_needed: str | None = Field(
        default=None,
        description="Explanation of what clarification is needed when the request is unclear.",
    )


class ExtractionOutput(BaseModel):
    """Structured LLM output for information extraction."""

    model_config = ConfigDict(str_strip_whitespace=True)

    category: RequestCategory
    concern_description: str | None = None
    incident_period: str | None = None
    case_reference: str | None = None
    submission_period: str | None = None
    policy_topic: str | None = None
    clarification_needed: str | None = None

    def to_extracted_information(self) -> ExtractedInformation:
        """Convert to the public ExtractedInformation schema."""
        return ExtractedInformation(
            concern_description=self.concern_description,
            incident_period=self.incident_period,
            case_reference=self.case_reference,
            submission_period=self.submission_period,
            policy_topic=self.policy_topic,
        )


class ValidationResult(BaseModel):
    """Deterministic validation result returned by validate_request."""

    is_valid: bool
    missing_information: list[str] = Field(default_factory=list)
    clarification_message: str | None = None


class PolicyReference(BaseModel):
    """Grounded policy reference returned by the MCP search_policy tool."""

    model_config = ConfigDict(str_strip_whitespace=True)

    policy_id: str = Field(..., min_length=1)
    policy_title: str = Field(..., min_length=1)
    source_filename: str = Field(..., min_length=1)
    relevant_excerpt: str = Field(..., min_length=1)


class EvidenceEvaluation(BaseModel):
    """Outcome of evaluating retrieved MCP policy evidence."""

    policy_found: bool
    evidence_sufficient: bool
    requires_human_review: bool
    evaluation_summary: str


class RecommendationOutput(BaseModel):
    """Structured LLM output for evidence-grounded recommendation synthesis."""

    model_config = ConfigDict(str_strip_whitespace=True)

    evidence_sufficient: bool = Field(
        ...,
        description="True only if retrieved policy excerpts directly support answering the request.",
    )
    recommendation: str = Field(
        ...,
        min_length=1,
        description="Advisory recommendation strictly grounded in retrieved policy evidence.",
    )
    reasoning: str = Field(
        ...,
        min_length=1,
        description="Concise explanation connecting the request, rules, and policy evidence.",
    )


class TriageResponse(BaseModel):
    """Final structured JSON response returned by the Request Triage Agent."""

    category: RequestCategory
    extracted_information: ExtractedInformation
    missing_information: list[str] = Field(default_factory=list)
    recommended_action: RecommendedAction
    recommendation: str
    reasoning: str
    policy_references: list[PolicyReference] = Field(default_factory=list)
    policy_information_sufficient: bool
    retrieval_error: str | None = None
    advisory: bool = True
