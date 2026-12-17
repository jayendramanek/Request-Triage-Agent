"""Structured information extraction component."""

from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from agent.llm import invoke_structured_llm
from agent.prompts import EXTRACTION_SYSTEM_PROMPT
from agent.schemas import ExtractionOutput, RequestCategory


def extract_request_information(
    user_request: str,
    category: RequestCategory,
    chat_model: BaseChatModel,
) -> ExtractionOutput:
    """Extract structured request fields using the LLM without inventing missing values."""
    messages = [
        SystemMessage(content=EXTRACTION_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"Classified category: {category}\n"
                f"Employee request:\n{user_request.strip()}"
            )
        ),
    ]
    extracted = invoke_structured_llm(chat_model, ExtractionOutput, messages)
    # Keep the upstream category consistent while preserving extracted fields
    if extracted.category != category:
        extracted = extracted.model_copy(update={"category": category})
    return extracted
