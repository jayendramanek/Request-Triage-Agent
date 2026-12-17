"""CLI entrypoint for the Request Triage Agent."""

from __future__ import annotations

import argparse
import json
import logging
import sys

from agent.config import load_settings
from agent.graph import RequestTriageAgent
from agent.schemas import TriageResponse


def _configure_logging(level_name: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level_name.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stderr,
    )


def format_cli_response(response: TriageResponse) -> str:
    """Render a TriageResponse in a clean, readable CLI layout."""
    lines: list[str] = [
        "",
        f"Category: {response.category}",
        "",
        "Extracted Information:",
    ]

    info = response.extracted_information
    extracted_fields = [
        ("Concern description", info.concern_description),
        ("Incident period", info.incident_period),
        ("Case reference", info.case_reference),
        ("Submission period", info.submission_period),
        ("Policy topic", info.policy_topic),
    ]
    any_extracted = False
    for label, value in extracted_fields:
        if value:
            lines.append(f"- {label}: {value}")
            any_extracted = True
    if not any_extracted:
        lines.append("- None")

    lines.append("")
    lines.append("Missing Information:")
    if response.missing_information:
        for item in response.missing_information:
            lines.append(f"- {item}")
    else:
        lines.append("- None")

    lines.extend(
        [
            "",
            "Recommended Action:",
            response.recommended_action,
            "",
            "Recommendation:",
            response.recommendation,
            "",
            "Reasoning:",
            response.reasoning,
            "",
            "Policy References:",
        ]
    )

    if response.policy_references:
        for ref in response.policy_references:
            lines.append(
                f"- [{ref.policy_id}] {ref.policy_title} ({ref.source_filename}): "
                f"{ref.relevant_excerpt}"
            )
    else:
        lines.append("- None")

    lines.extend(
        [
            "",
            f"Policy Information Sufficient: {response.policy_information_sufficient}",
            f"Retrieval Error: {response.retrieval_error or 'None'}",
            "",
            "Advisory: This recommendation is not a final business decision.",
            "",
            "=" * 40,
        ]
    )
    return "\n".join(lines)


def _run_single_request(agent: RequestTriageAgent, request_text: str, as_json: bool) -> int:
    if not as_json:
        print("\nProcessing request...")
    response = agent.triage(request_text)
    if as_json:
        print(json.dumps(response.model_dump(), indent=2))
    else:
        print(format_cli_response(response))
    return 0


def _run_interactive_session(agent: RequestTriageAgent, as_json: bool) -> int:
    print("=" * 40)
    print("       REQUEST TRIAGE AGENT")
    print("=" * 40)
    print("Type 'exit' or 'quit' to end the session.\n")

    while True:
        try:
            user_input = input("Enter employee request:\n\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting Request Triage Agent.")
            return 0

        if not user_input:
            print("Please enter a request, or type 'exit' to quit.\n")
            continue

        if user_input.lower() in {"exit", "quit"}:
            print("Exiting Request Triage Agent.")
            return 0

        if not as_json:
            print("\nProcessing request...")
        response = agent.triage(user_input)
        if as_json:
            print(json.dumps(response.model_dump(), indent=2))
        else:
            print(format_cli_response(response))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Advisory AI Request Triage Agent using LangGraph and MCP."
    )
    parser.add_argument(
        "--request",
        "-r",
        type=str,
        default=None,
        help="Process a single employee request and exit.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output the structured TriageResponse as raw JSON.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI main function."""
    args = parse_args(argv)
    settings = load_settings()
    _configure_logging(settings.log_level)

    agent = RequestTriageAgent(settings=settings)
    if args.request is not None:
        return _run_single_request(agent, args.request, as_json=args.json)
    return _run_interactive_session(agent, as_json=args.json)


if __name__ == "__main__":
    raise SystemExit(main())
