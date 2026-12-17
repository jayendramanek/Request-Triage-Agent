"""Shared pytest fixtures and deterministic mock LLM/MCP helpers."""

from __future__ import annotations

from typing import Any, Callable

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import BaseModel

from agent.schemas import (
    ClassificationOutput,
    ExtractionOutput,
    PolicyReference,
    RecommendationOutput,
)


class FakeStructuredChatModel(BaseChatModel):
    """Deterministic BaseChatModel mock supporting `with_structured_output`."""

    responder: Callable[[type[BaseModel], list[BaseMessage]], Any]

    @property
    def _llm_type(self) -> str:
        return "fake-structured-chat-model"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        raise NotImplementedError("Use with_structured_output in unit tests.")

    def with_structured_output(
        self,
        schema: type[BaseModel] | dict[str, Any],
        **kwargs: Any,
    ) -> Runnable[Any, Any]:
        def _run(messages: list[BaseMessage]) -> Any:
            return self.responder(schema, messages)  # type: ignore[arg-type]

        return RunnableLambda(_run)


def build_rule_based_fake_llm(
    evidence_sufficient_override: bool | None = None,
) -> FakeStructuredChatModel:
    """Create a deterministic fake LLM covering all test scenarios offline."""

    def _respond(schema: type[BaseModel], messages: list[BaseMessage]) -> Any:
        user_text = messages[-1].content if isinstance(messages[-1].content, str) else str(messages[-1].content)
        lower = user_text.lower()

        if schema is ClassificationOutput:
            if "two weeks ago" in lower or "case-" in lower or "follow up" in lower or "already submitted" in lower or "received an update" in lower:
                return ClassificationOutput(category="existing_case_follow_up", clarification_needed=None)
            if "what " in lower or "policy say" in lower or "guidance applies" in lower or "reimbursement policy" in lower:
                return ClassificationOutput(category="policy_guidance", clarification_needed=None)
            if "want to report" in lower or "become aware" in lower or "became aware" in lower or "report a" in lower or "how can i report" in lower:
                return ClassificationOutput(category="new_request", clarification_needed=None)
            return ClassificationOutput(
                category="other_or_unclear",
                clarification_needed="Please clarify whether you are reporting a new concern, following up on an existing case, or asking a policy question.",
            )

        if schema is ExtractionOutput:
            # Extract original request portion when formatted with "Employee request:\n..."
            req_part = user_text.split("Employee request:\n", 1)[-1]
            req_lower = req_part.lower()

            if "conflict of interest" in req_lower and ("last week" in req_lower or "procurement" in req_lower) and "two weeks ago" not in req_lower:
                return ExtractionOutput(
                    category="new_request",
                    concern_description="Possible conflict of interest involving a procurement decision"
                    if "procurement" in req_lower
                    else "Possible conflict of interest",
                    incident_period="last week" if "last week" in req_lower else None,
                    case_reference=None,
                    submission_period=None,
                    policy_topic=None,
                    clarification_needed=None,
                )

            if "want to report something" in req_lower:
                return ExtractionOutput(
                    category="new_request",
                    concern_description=None,
                    incident_period=None,
                    case_reference=None,
                    submission_period=None,
                    policy_topic=None,
                    clarification_needed="Please describe the concern and when it occurred.",
                )

            if "safety issue" in req_lower and "yesterday" not in req_lower and "last" not in req_lower:
                return ExtractionOutput(
                    category="new_request",
                    concern_description="Safety issue in the warehouse",
                    incident_period=None,
                    case_reference=None,
                    submission_period=None,
                    policy_topic=None,
                    clarification_needed=None,
                )

            if "last tuesday" in req_lower and "something happened" in req_lower:
                return ExtractionOutput(
                    category="new_request",
                    concern_description=None,
                    incident_period="last Tuesday",
                    case_reference=None,
                    submission_period=None,
                    policy_topic=None,
                    clarification_needed=None,
                )

            if "case-2026-0198" in req_lower:
                return ExtractionOutput(
                    category="existing_case_follow_up",
                    concern_description=None,
                    incident_period=None,
                    case_reference="CASE-2026-0198",
                    submission_period=None,
                    policy_topic=None,
                    clarification_needed=None,
                )

            if "two weeks ago" in req_lower:
                return ExtractionOutput(
                    category="existing_case_follow_up",
                    concern_description="Possible conflict of interest" if "conflict of interest" in req_lower else None,
                    incident_period=None,
                    case_reference=None,
                    submission_period="two weeks ago",
                    policy_topic=None,
                    clarification_needed=None,
                )

            if "follow up on my case" in req_lower:
                return ExtractionOutput(
                    category="existing_case_follow_up",
                    concern_description=None,
                    incident_period=None,
                    case_reference=None,
                    submission_period=None,
                    policy_topic=None,
                    clarification_needed="Provide case reference or submission period.",
                )

            if "international relocation reimbursement" in req_lower:
                return ExtractionOutput(
                    category="policy_guidance",
                    policy_topic="international relocation reimbursement policy",
                )

            if "conflicts of interest" in req_lower or "conflict of interest" in req_lower:
                return ExtractionOutput(
                    category="policy_guidance",
                    policy_topic="conflicts of interest",
                )

            return ExtractionOutput(
                category="other_or_unclear",
                clarification_needed="Please clarify what workplace policy or concern you need help with.",
            )

        if schema is RecommendationOutput:
            sufficient = True if evidence_sufficient_override is None else evidence_sufficient_override
            if not sufficient:
                return RecommendationOutput(
                    evidence_sufficient=False,
                    recommendation="The retrieved policy excerpts do not fully address your specific question.",
                    reasoning="Retrieved synthetic policy excerpts lack sufficient detail for a definitive answer.",
                )

            if "existing_case_follow_up" in user_text:
                channel_phrase = " through the Case Intake Desk" if "Case Intake Desk" in user_text else ""
                return RecommendationOutput(
                    evidence_sufficient=True,
                    recommendation=(
                        f"Do not submit a duplicate new request. Follow up on your existing case{channel_phrase} "
                        "using your case reference or approximate submission period (POL-002, case_management_policy.md). "
                        "This recommendation is advisory."
                    ),
                    reasoning="Case Management Policy (POL-002) instructs employees to follow up using their submission period or case reference rather than opening a duplicate request.",
                )

            if "new_request" in user_text:
                return RecommendationOutput(
                    evidence_sufficient=True,
                    recommendation=(
                        "Submit a new concern through the Ethics and Compliance Intake Portal or Integrity "
                        "Helpline including your concern description and approximate incident period "
                        "(POL-001 / POL-004). This recommendation is advisory."
                    ),
                    reasoning="The request includes both a concern description and incident period, matching the intake requirements in the synthetic policies.",
                )

            if "participating in or influencing" in user_text:
                return RecommendationOutput(
                    evidence_sufficient=True,
                    recommendation=(
                        "Under the Conflict of Interest Policy (POL-001, conflict_of_interest_policy.md), "
                        "employees must promptly disclose any situation that may create an actual or perceived "
                        "conflict of interest before participating in or influencing a related business decision. "
                        "This recommendation is advisory."
                    ),
                    reasoning="Retrieved Section 2 excerpt from POL-001 directly answers the employee's conflict of interest guidance question.",
                )

            return RecommendationOutput(
                evidence_sufficient=True,
                recommendation=(
                    "Under the Conflict of Interest Policy (POL-001, conflict_of_interest_policy.md), "
                    "employees should disclose possible conflicts of interest promptly, recuse from affected "
                    "procurement or business decisions, and submit concerns through the Ethics and Compliance "
                    "Intake Portal. This recommendation is advisory."
                ),
                reasoning="Retrieved excerpts from POL-001 directly answer the employee's conflict of interest guidance question.",
            )

        raise ValueError(f"Unsupported schema in fake LLM: {schema}")

    return FakeStructuredChatModel(responder=_respond)


class StubMCPPolicyClient:
    """In-memory stub simulating MCPPolicyClient behavior and call tracking."""

    def __init__(
        self,
        results: list[PolicyReference] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.results = results if results is not None else []
        self.error = error
        self.calls: list[tuple[str, str]] = []

    def search_policy_sync(self, query: str, category: str = "") -> list[PolicyReference]:
        self.calls.append((query, category))
        if self.error is not None:
            raise self.error
        return list(self.results)
