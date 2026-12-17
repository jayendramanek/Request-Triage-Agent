"""Request classification component."""

from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from agent.llm import invoke_structured_llm
from agent.prompts import CLASSIFICATION_SYSTEM_PROMPT
from agent.schemas import ClassificationOutput


def classify_user_request(user_request: str, chat_model: BaseChatModel) -> ClassificationOutput:
    """Classify an incoming employee request into one of the four supported categories."""
    messages = [
        SystemMessage(content=CLASSIFICATION_SYSTEM_PROMPT),
        HumanMessage(content=f"Employee request:\n{user_request.strip()}"),
    ]
    return invoke_structured_llm(chat_model, ClassificationOutput, messages)
