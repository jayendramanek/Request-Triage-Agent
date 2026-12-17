"""LLM provider abstraction supporting Ollama and OpenAI via LangChain."""

from __future__ import annotations

import logging
from typing import Any, TypeVar

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from pydantic import BaseModel, ValidationError

from agent.config import Settings

logger = logging.getLogger(__name__)

TModel = TypeVar("TModel", bound=BaseModel)


class LLMInvocationError(RuntimeError):
    """Raised when an LLM call fails or returns an invalid structured payload."""


def create_chat_model(settings: Settings) -> BaseChatModel:
    """Instantiate a LangChain chat model for the configured provider."""
    provider = settings.llm_provider.lower()

    if provider == "ollama":
        from langchain_ollama import ChatOllama

        logger.debug(
            "Creating ChatOllama client (model=%s, base_url=%s)",
            settings.ollama_model,
            settings.ollama_base_url,
        )
        return ChatOllama(
            model=settings.ollama_model,
            base_url=settings.ollama_base_url,
            temperature=settings.llm_temperature,
        )

    if provider == "openai":
        if not settings.openai_api_key:
            raise LLMInvocationError(
                "OPENAI_API_KEY is not configured. Set it in your environment or .env file."
            )
        from langchain_openai import ChatOpenAI

        logger.debug("Creating ChatOpenAI client (model=%s)", settings.openai_model)
        return ChatOpenAI(
            model=settings.openai_model,
            api_key=settings.openai_api_key,
            temperature=settings.llm_temperature,
            timeout=settings.llm_timeout_seconds,
        )

    raise LLMInvocationError(
        f"Unsupported LLM_PROVIDER '{settings.llm_provider}'. Expected 'ollama' or 'openai'."
    )


def invoke_structured_llm(
    chat_model: BaseChatModel,
    schema: type[TModel],
    messages: list[BaseMessage],
) -> TModel:
    """Invoke a chat model with Pydantic structured output and validate safely."""
    try:
        structured_runnable = chat_model.with_structured_output(schema)
        raw_result: Any = structured_runnable.invoke(messages)
    except ValidationError as exc:
        logger.warning("LLM output failed Pydantic validation for %s: %s", schema.__name__, exc)
        raise LLMInvocationError(f"Invalid structured LLM response: {exc}") from exc
    except Exception as exc:
        # Never log raw exception chains if they could contain request headers/secrets;
        # log concise error type and message.
        logger.error("LLM invocation failed (%s): %s", type(exc).__name__, exc)
        raise LLMInvocationError(f"LLM invocation failed: {type(exc).__name__}: {exc}") from exc

    if isinstance(raw_result, schema):
        return raw_result

    if isinstance(raw_result, dict):
        try:
            return schema.model_validate(raw_result)
        except ValidationError as exc:
            logger.warning("Malformed dict returned by LLM for %s: %s", schema.__name__, exc)
            raise LLMInvocationError(f"Malformed structured LLM response: {exc}") from exc

    logger.warning(
        "Unexpected LLM return type %s when expecting %s",
        type(raw_result).__name__,
        schema.__name__,
    )
    raise LLMInvocationError(
        f"Malformed LLM response: expected {schema.__name__}, got {type(raw_result).__name__}."
    )
