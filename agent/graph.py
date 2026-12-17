"""LangGraph workflow construction and execution entrypoint."""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.graph import END, START, StateGraph

from agent.config import Settings, load_settings
from agent.llm import LLMInvocationError, create_chat_model
from agent.mcp_client import MCPPolicyClient
from agent.nodes import TriageNodes, route_after_validation
from agent.schemas import ExtractedInformation, TriageResponse
from agent.state import TriageState

logger = logging.getLogger(__name__)


def build_triage_graph(
    chat_model: BaseChatModel,
    mcp_client: MCPPolicyClient,
) -> Any:
    """Compile the single common LangGraph workflow for request triage."""
    nodes = TriageNodes(chat_model=chat_model, mcp_client=mcp_client)

    workflow = StateGraph(TriageState)
    workflow.add_node("classify_request", nodes.classify_request)
    workflow.add_node("extract_information", nodes.extract_information)
    workflow.add_node("validate_information", nodes.validate_information)
    workflow.add_node("return_missing_information", nodes.return_missing_information)
    workflow.add_node("search_policy", nodes.search_policy)
    workflow.add_node("evaluate_policy_evidence", nodes.evaluate_policy_evidence)
    workflow.add_node("generate_recommendation", nodes.generate_recommendation)

    workflow.add_edge(START, "classify_request")
    workflow.add_edge("classify_request", "extract_information")
    workflow.add_edge("extract_information", "validate_information")
    workflow.add_conditional_edges(
        "validate_information",
        route_after_validation,
        {
            "search_policy": "search_policy",
            "return_missing_information": "return_missing_information",
        },
    )
    workflow.add_edge("return_missing_information", END)
    workflow.add_edge("search_policy", "evaluate_policy_evidence")
    workflow.add_edge("evaluate_policy_evidence", "generate_recommendation")
    workflow.add_edge("generate_recommendation", END)

    return workflow.compile()


class RequestTriageAgent:
    """High-level facade encapsulating settings, LLM, MCP client, and LangGraph workflow."""

    def __init__(
        self,
        settings: Settings | None = None,
        chat_model: BaseChatModel | None = None,
        mcp_client: MCPPolicyClient | None = None,
    ) -> None:
        self.settings = settings or load_settings()
        self._chat_model = chat_model
        self.mcp_client = mcp_client or MCPPolicyClient(self.settings)
        self._graph: Any = None

    def _ensure_graph(self) -> Any:
        if self._graph is None:
            model = self._chat_model or create_chat_model(self.settings)
            self._graph = build_triage_graph(chat_model=model, mcp_client=self.mcp_client)
        return self._graph

    def triage(self, user_request: str) -> TriageResponse:
        """Process a single employee request and return a validated TriageResponse."""
        try:
            graph = self._ensure_graph()
            final_state: TriageState = graph.invoke({"user_request": user_request})
            response = final_state.get("final_response")
            if isinstance(response, TriageResponse):
                return response
            return TriageResponse.model_validate(response)
        except LLMInvocationError as exc:
            logger.error("Agent initialization/LLM configuration error: %s", exc)
            return TriageResponse(
                category="other_or_unclear",
                extracted_information=ExtractedInformation(),
                missing_information=["request_processing_unavailable"],
                recommended_action="request_missing_information",
                recommendation=(
                    f"Unable to process request due to LLM configuration or connection error: {exc} "
                    "(Advisory only; not a final business decision.)"
                ),
                reasoning="The workflow could not connect to the configured LLM provider.",
                policy_references=[],
                policy_information_sufficient=False,
                retrieval_error=None,
                advisory=True,
            )
        except Exception as exc:
            logger.exception("Unhandled error in RequestTriageAgent.triage")
            return TriageResponse(
                category="other_or_unclear",
                extracted_information=ExtractedInformation(),
                missing_information=["unexpected_workflow_error"],
                recommended_action="request_missing_information",
                recommendation=(
                    f"An unexpected error occurred while triaging your request ({type(exc).__name__}). "
                    "Please try again or contact Human Resources. "
                    "(Advisory only; not a final business decision.)"
                ),
                reasoning=f"Workflow terminated safely after encountering {type(exc).__name__}: {exc}",
                policy_references=[],
                policy_information_sufficient=False,
                retrieval_error=None,
                advisory=True,
            )
