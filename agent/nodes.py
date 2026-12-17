"""LangGraph workflow nodes for the Request Triage Agent."""

from __future__ import annotations

import logging
from typing import Callable

from langchain_core.language_models.chat_models import BaseChatModel

from agent.classifier import classify_user_request
from agent.extractor import extract_request_information
from agent.llm import LLMInvocationError
from agent.mcp_client import MCPClientError, MCPPolicyClient
from agent.recommender import (
    build_grounded_recommendation,
    evaluate_retrieved_evidence,
    target_action_for_category,
)
from agent.schemas import (
    ExtractedInformation,
    TriageResponse,
)
from agent.state import TriageState
from agent.validator import validate_request

logger = logging.getLogger(__name__)


def _build_search_query(user_request: str, extracted: ExtractedInformation) -> str:
    """Build a focused policy search query from extracted fields and user request."""
    parts: list[str] = []
    for candidate in (
        extracted.policy_topic,
        extracted.concern_description,
        user_request.strip(),
    ):
        if candidate and candidate.strip() and candidate.strip() not in parts:
            parts.append(candidate.strip())
    return " ".join(parts)


class TriageNodes:
    """Container binding dependencies (LLM and MCP client) to LangGraph node functions."""

    def __init__(self, chat_model: BaseChatModel, mcp_client: MCPPolicyClient) -> None:
        self.chat_model = chat_model
        self.mcp_client = mcp_client

    def classify_request(self, state: TriageState) -> TriageState:
        """Node 1: Classify the incoming employee request into one of four categories."""
        user_request = (state.get("user_request") or "").strip()
        if not user_request:
            return {
                "category": "other_or_unclear",
                "clarification_needed": "The request was empty. Please provide details about your inquiry.",
            }

        try:
            result = classify_user_request(user_request, self.chat_model)
            logger.info("Classified request as category=%s", result.category)
            return {
                "category": result.category,
                "clarification_needed": result.clarification_needed,
                "llm_error": None,
            }
        except LLMInvocationError as exc:
            logger.error("Classification failed: %s", exc)
            return {
                "category": "other_or_unclear",
                "clarification_needed": (
                    "The request could not be classified because the language model "
                    "was unavailable or returned an invalid response."
                ),
                "llm_error": str(exc),
            }

    def extract_information(self, state: TriageState) -> TriageState:
        """Node 2: Extract structured fields without inventing missing information."""
        if state.get("llm_error"):
            return {"extracted_information": ExtractedInformation()}

        user_request = (state.get("user_request") or "").strip()
        category = state.get("category", "other_or_unclear")
        if not user_request:
            return {"extracted_information": ExtractedInformation()}

        try:
            extracted = extract_request_information(user_request, category, self.chat_model)
            info = extracted.to_extracted_information()
            clarification = extracted.clarification_needed or state.get("clarification_needed")
            logger.info("Extracted information for category=%s: %s", category, info.model_dump())
            return {
                "extracted_information": info,
                "clarification_needed": clarification,
            }
        except LLMInvocationError as exc:
            logger.error("Information extraction failed: %s", exc)
            return {
                "extracted_information": ExtractedInformation(),
                "clarification_needed": (
                    "Required details could not be extracted because the language model "
                    "failed or returned an invalid response."
                ),
                "llm_error": str(exc),
            }

    def validate_information(self, state: TriageState) -> TriageState:
        """Node 3: Apply deterministic business rules to check mandatory fields."""
        if state.get("llm_error"):
            return {
                "is_information_sufficient": False,
                "missing_information": ["request_processing_unavailable"],
                "clarification_message": state.get("clarification_needed")
                or "Unable to validate request due to upstream LLM failure.",
            }

        category = state.get("category", "other_or_unclear")
        extracted = state.get("extracted_information") or ExtractedInformation()
        clarification_needed = state.get("clarification_needed")

        validation = validate_request(
            category=category,
            extracted_information=extracted,
            clarification_needed=clarification_needed,
        )
        logger.info(
            "Validation for category=%s -> is_valid=%s missing=%s",
            category,
            validation.is_valid,
            validation.missing_information,
        )
        return {
            "is_information_sufficient": validation.is_valid,
            "missing_information": validation.missing_information,
            "clarification_message": validation.clarification_message,
        }

    def return_missing_information(self, state: TriageState) -> TriageState:
        """Terminal branch when information is insufficient or request is unclear."""
        category = state.get("category", "other_or_unclear")
        extracted = state.get("extracted_information") or ExtractedInformation()
        missing = state.get("missing_information", [])
        clarification = state.get("clarification_message") or (
            "Additional information is needed before policy guidance can be provided."
        )
        llm_error = state.get("llm_error")

        if llm_error:
            recommendation = (
                "Your request could not be processed automatically at this time due to a "
                f"model error ({llm_error}). Please try again or contact Human Resources "
                "for direct assistance. (Advisory only; not a final business decision.)"
            )
            reasoning = (
                "LLM processing failed prior to policy search, so the MCP policy tool "
                "was not invoked and no policy guidance was fabricated."
            )
        else:
            recommendation = (
                f"{clarification} (Advisory only; not a final business decision.)"
            )
            if category == "other_or_unclear":
                reasoning = (
                    "The request could not be reliably classified into a supported category. "
                    "Per policy rules, unrelated policy documents were not searched and "
                    "clarification is requested."
                )
            else:
                reasoning = (
                    f"The request was classified as '{category}', but mandatory information "
                    f"is missing ({', '.join(missing)}). Policy search was skipped until "
                    "the required details are provided."
                )

        response = TriageResponse(
            category=category,
            extracted_information=extracted,
            missing_information=missing,
            recommended_action="request_missing_information",
            recommendation=recommendation,
            reasoning=reasoning,
            policy_references=[],
            policy_information_sufficient=False,
            retrieval_error=None,
            advisory=True,
        )
        return {"final_response": response}

    def search_policy(self, state: TriageState) -> TriageState:
        """Node 4: Invoke the external MCP server's `search_policy` tool."""
        user_request = state.get("user_request", "")
        category = state.get("category", "policy_guidance")
        extracted = state.get("extracted_information") or ExtractedInformation()
        query = _build_search_query(user_request, extracted)

        try:
            references = self.mcp_client.search_policy_sync(query=query, category=category)
            logger.info("MCP search_policy returned %d reference(s)", len(references))
            return {
                "search_query": query,
                "policy_references": references,
                "retrieval_error": None,
            }
        except MCPClientError as exc:
            logger.error("MCP policy search failed: %s", exc)
            return {
                "search_query": query,
                "policy_references": [],
                "retrieval_error": str(exc),
            }
        except Exception as exc:
            logger.exception("Unexpected error during MCP search_policy invocation.")
            return {
                "search_query": query,
                "policy_references": [],
                "retrieval_error": f"Unexpected MCP client error: {type(exc).__name__}: {exc}",
            }

    def evaluate_policy_evidence(self, state: TriageState) -> TriageState:
        """Node 5: Evaluate whether retrieved MCP results exist and can support guidance."""
        references = state.get("policy_references") or []
        retrieval_error = state.get("retrieval_error")
        evaluation = evaluate_retrieved_evidence(
            policy_references=references,
            retrieval_error=retrieval_error,
        )
        logger.info(
            "Evidence evaluation: policy_found=%s sufficient=%s",
            evaluation.policy_found,
            evaluation.evidence_sufficient,
        )
        return {"evidence_evaluation": evaluation}

    def generate_recommendation(self, state: TriageState) -> TriageState:
        """Node 6: Generate grounded structured TriageResponse."""
        user_request = state.get("user_request", "")
        category = state.get("category", "other_or_unclear")
        extracted = state.get("extracted_information") or ExtractedInformation()
        missing = state.get("missing_information", [])
        references = state.get("policy_references") or []
        retrieval_error = state.get("retrieval_error")
        evaluation = state.get("evidence_evaluation") or evaluate_retrieved_evidence(
            references, retrieval_error
        )

        action, recommendation, reasoning, is_sufficient = build_grounded_recommendation(
            user_request=user_request,
            category=category,
            extracted_information=extracted,
            policy_references=references,
            evidence_evaluation=evaluation,
            retrieval_error=retrieval_error,
            chat_model=self.chat_model,
        )

        # Ensure strict alignment of allowed recommended_action values
        if action not in {
            "provide_policy_guidance",
            "request_missing_information",
            "follow_up_existing_case",
            "submit_new_request",
        }:
            action = target_action_for_category(category)

        response = TriageResponse(
            category=category,
            extracted_information=extracted,
            missing_information=missing,
            recommended_action=action,
            recommendation=recommendation,
            reasoning=reasoning,
            policy_references=references,
            policy_information_sufficient=is_sufficient,
            retrieval_error=retrieval_error,
            advisory=True,
        )
        return {"final_response": response}


def route_after_validation(state: TriageState) -> str:
    """Conditional edge router after validate_information."""
    if state.get("is_information_sufficient"):
        return "search_policy"
    return "return_missing_information"
