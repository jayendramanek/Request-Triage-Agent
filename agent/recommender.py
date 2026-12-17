"""Policy evidence evaluation and grounded advisory recommendation synthesis."""

from __future__ import annotations

import json
import logging

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from agent.citation_validator import validate_factual_grounding, validate_output_citations
from agent.llm import LLMInvocationError, invoke_structured_llm
from agent.prompts import RECOMMENDATION_SYSTEM_PROMPT
from agent.schemas import (
    EvidenceEvaluation,
    ExtractedInformation,
    PolicyReference,
    RecommendationOutput,
    RecommendedAction,
    RequestCategory,
)
from agent.security import wrap_untrusted_request

logger = logging.getLogger(__name__)

_CATEGORY_TO_ACTION: dict[RequestCategory, RecommendedAction] = {
    "new_request": "submit_new_request",
    "existing_case_follow_up": "follow_up_existing_case",
    "policy_guidance": "provide_policy_guidance",
    "other_or_unclear": "request_missing_information",
}


def target_action_for_category(category: RequestCategory) -> RecommendedAction:
    """Return the allowed recommended_action for a validated category."""
    return _CATEGORY_TO_ACTION.get(category, "request_missing_information")


def evaluate_retrieved_evidence(
    policy_references: list[PolicyReference],
    retrieval_error: str | None,
) -> EvidenceEvaluation:
    """Perform deterministic pre-synthesis evaluation of MCP policy retrieval output.

    Note: Retrieving a document does not by itself establish evidence sufficiency;
    sufficiency stays False until content evaluation confirms support.
    """
    if retrieval_error:
        return EvidenceEvaluation(
            policy_found=False,
            evidence_sufficient=False,
            requires_human_review=True,
            evaluation_summary=f"Policy retrieval failed: {retrieval_error}",
        )

    if not policy_references:
        return EvidenceEvaluation(
            policy_found=False,
            evidence_sufficient=False,
            requires_human_review=True,
            evaluation_summary="No matching synthetic policy documents were found for this request.",
        )

    return EvidenceEvaluation(
        policy_found=True,
        evidence_sufficient=False,
        requires_human_review=True,
        evaluation_summary=(
            f"Retrieved {len(policy_references)} verified policy reference(s); "
            "pending content sufficiency evaluation."
        ),
    )


def _deterministic_excerpt_fallback(
    policy_references: list[PolicyReference],
    reason_prefix: str,
) -> tuple[str, str]:
    """Conservatively present verified MCP excerpts and recommend human review."""
    citations = "; ".join(
        f"{ref.policy_id} ({ref.source_filename})" for ref in policy_references
    )
    top_excerpt = policy_references[0].relevant_excerpt
    recommendation = (
        f"Retrieved verified synthetic policy excerpt from {citations}: {top_excerpt} "
        "Because automated evidence sufficiency could not be confirmed, please consult "
        "a human reviewer (HR or Ethics & Compliance) before acting. "
        "(Advisory only; not a final business decision.)"
    )
    reasoning = (
        f"Policy search returned {len(policy_references)} verified reference(s) ({citations}). "
        f"{reason_prefix} Sufficiency is marked false and human review is recommended."
    )
    return recommendation, reasoning


def build_grounded_recommendation(
    user_request: str,
    category: RequestCategory,
    extracted_information: ExtractedInformation,
    policy_references: list[PolicyReference],
    evidence_evaluation: EvidenceEvaluation,
    retrieval_error: str | None,
    chat_model: BaseChatModel,
) -> tuple[RecommendedAction, str, str, bool]:
    """Synthesize an advisory recommendation strictly grounded in retrieved policy evidence."""
    action = target_action_for_category(category)

    # Case D: MCP server unavailable or retrieval error
    if retrieval_error:
        recommendation = (
            "Policy guidance could not be retrieved because the policy search service "
            "encountered an error. Please consult Human Resources or Ethics & Compliance "
            "for human review rather than acting on unverified assumptions. "
            "(Advisory only; not a final business decision.)"
        )
        reasoning = (
            f"The request was classified as '{category}' with sufficient input details, "
            f"but policy retrieval failed ({retrieval_error}). To avoid fabricating policy "
            "guidance, no policy citations were generated."
        )
        return action, recommendation, reasoning, False

    # Case B: Controlled empty search result (unsupported or uncovered topic)
    if not policy_references:
        recommendation = (
            "No matching guidance was found in the available synthetic policy documents "
            "for this request. Please escalate this inquiry to Human Resources or an "
            "appropriate human reviewer for assistance. "
            "(Advisory only; not a final business decision.)"
        )
        reasoning = (
            f"The MCP policy search executed successfully for category '{category}', "
            "but returned zero matching policy documents. Per grounding rules, no "
            "unsupported policy guidance is provided."
        )
        return action, recommendation, reasoning, False

    # Cases A and C: Retrieved policies exist -> evaluate relevance with LLM
    evidence_payload = [ref.model_dump() for ref in policy_references]
    wrapped_request = wrap_untrusted_request(user_request)
    prompt_content = (
        f"Employee request:\n{wrapped_request}\n"
        f"Category: {category}\n"
        f"Extracted information: {extracted_information.model_dump_json()}\n"
        f"Retrieved policy references (JSON):\n{json.dumps(evidence_payload, indent=2)}"
    )
    messages = [
        SystemMessage(content=RECOMMENDATION_SYSTEM_PROMPT),
        HumanMessage(content=prompt_content),
    ]

    try:
        synth = invoke_structured_llm(chat_model, RecommendationOutput, messages)

        # 1. Programmatic identifier citation validation
        citation_check = validate_output_citations(
            texts=[synth.recommendation, synth.reasoning],
            allowed_references=policy_references,
        )
        if not citation_check.is_valid:
            logger.warning(
                "Blocked hallucinated citations from LLM output: ids=%s files=%s",
                citation_check.invalid_policy_ids,
                citation_check.invalid_filenames,
            )
            recommendation, reasoning = _deterministic_excerpt_fallback(
                policy_references=policy_references,
                reason_prefix=(
                    "Generated LLM prose cited unverified policy source(s) "
                    f"({', '.join(citation_check.invalid_policy_ids + citation_check.invalid_filenames)}) "
                    "not returned by MCP."
                ),
            )
            return action, recommendation, reasoning, False

        # 2. Programmatic factual-claim grounding check
        grounding_check = validate_factual_grounding(
            recommendation=synth.recommendation,
            allowed_references=policy_references,
            user_request=user_request,
            reasoning=synth.reasoning,
        )
        if not grounding_check.is_grounded:
            logger.warning("Blocked ungrounded factual claim in LLM output: %s", grounding_check.reason)
            recommendation, reasoning = _deterministic_excerpt_fallback(
                policy_references=policy_references,
                reason_prefix=grounding_check.reason or "Generated recommendation failed factual grounding.",
            )
            return action, recommendation, reasoning, False

        if not synth.evidence_sufficient:
            recommendation = (
                f"{synth.recommendation} Because retrieved policy evidence is not fully "
                "sufficient, please consult a human reviewer (HR or Ethics & Compliance) "
                "for clarification. (Advisory only; not a final business decision.)"
            )
            return action, recommendation, synth.reasoning, False

        return action, synth.recommendation, synth.reasoning, True
    except LLMInvocationError as exc:
        logger.warning("Falling back conservatively due to LLM error during evidence evaluation: %s", exc)
        recommendation, reasoning = _deterministic_excerpt_fallback(
            policy_references=policy_references,
            reason_prefix=(
                f"Automated evidence evaluation could not complete ({exc}), so retrieved "
                "excerpts are shown conservatively without claiming sufficiency."
            ),
        )
        return action, recommendation, reasoning, False
