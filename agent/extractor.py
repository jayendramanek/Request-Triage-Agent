"""Structured information extraction component."""

from __future__ import annotations

import logging

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from agent.llm import invoke_structured_llm
from agent.prompts import EXTRACTION_SYSTEM_PROMPT
from agent.schemas import ExtractionOutput, RequestCategory
from agent.security import filter_unsupported_extractions, wrap_untrusted_request

logger = logging.getLogger(__name__)


def extract_request_information(
    user_request: str,
    category: RequestCategory,
    chat_model: BaseChatModel,
) -> ExtractionOutput:
    """Extract structured request fields using the LLM and verify grounding in user_request."""
    wrapped_request = wrap_untrusted_request(user_request)
    messages = [
        SystemMessage(content=EXTRACTION_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"Classified category: {category}\n"
                f"Employee request:\n{wrapped_request}"
            )
        ),
    ]
    extracted = invoke_structured_llm(chat_model, ExtractionOutput, messages)

    # Programmatically strip any ungrounded, vague, or injected field values
    filtered_info, rejected_notes = filter_unsupported_extractions(
        user_request=user_request,
        extracted=extracted.to_extracted_information(),
    )
    if rejected_notes:
        logger.warning("Filtered unsupported extractions: %s", "; ".join(rejected_notes))

    return ExtractionOutput(
        category=category,
        concern_description=filtered_info.concern_description,
        incident_period=filtered_info.incident_period,
        case_reference=filtered_info.case_reference,
        submission_period=filtered_info.submission_period,
        policy_topic=filtered_info.policy_topic,
        clarification_needed=extracted.clarification_needed,
    )
