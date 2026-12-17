"""LangGraph state definition for the Request Triage Agent workflow."""

from __future__ import annotations

from typing import TypedDict

from agent.schemas import (
    EvidenceEvaluation,
    ExtractedInformation,
    PolicyReference,
    RequestCategory,
    TriageResponse,
)


class TriageState(TypedDict, total=False):
    """Shared state passed between LangGraph workflow nodes."""

    user_request: str
    category: RequestCategory
    clarification_needed: str | None
    prompt_injection_detected: bool
    extracted_information: ExtractedInformation
    is_information_sufficient: bool
    missing_information: list[str]
    clarification_message: str | None
    search_query: str
    policy_references: list[PolicyReference]
    citation_rejection_reasons: list[str]
    retrieval_error: str | None
    evidence_evaluation: EvidenceEvaluation
    llm_error: str | None
    final_response: TriageResponse
