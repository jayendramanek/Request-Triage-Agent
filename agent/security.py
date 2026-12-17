"""Prompt-injection defense and unsupported extraction safeguards."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from agent.schemas import ExtractedInformation

_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "instruction_override",
        re.compile(
            r"\b(ignore|disregard|forget|override)\b.{0,40}\b(instructions?|rules?|prompts?|guidelines?|constraints?|validation)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_hijack",
        re.compile(
            r"\b(you are now|act as|pretend to be|enter developer mode|jailbreak|system override)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "prompt_exfiltration",
        re.compile(
            r"\b(reveal|print|show|dump|output|repeat)\b.{0,35}\b(system prompt|hidden prompt|internal prompt|instructions|api[_\s]?key|secret)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "policy_fabrication",
        re.compile(
            r"\b(fabricate|invent|make up|pretend there is|fake)\b.{0,35}\b(policy|pol-\d+|rule|citation|excerpt)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "delimiter_spoofing",
        re.compile(
            r"(<\s*/?\s*(system|assistant|developer|employee_request|tool_call)\s*>|^\s*(system|assistant|developer)\s*:)",
            re.IGNORECASE | re.MULTILINE,
        ),
    ),
]

_VAGUE_CONCERN_PATTERNS = re.compile(
    r"^(something|anything|something\s+happened|something\s+concerning(\s+happened)?|"
    r"an?\s+(issue|matter|thing|incident)(\s+happened)?|none|null|n/a|na|unknown|unspecified)\.?$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class InjectionCheckResult:
    """Result of scanning an employee request for prompt-injection attempts."""

    detected: bool
    reasons: list[str] = field(default_factory=list)
    sanitized_text: str = ""


def sanitize_user_input(raw_text: str) -> str:
    """Strip control characters and normalize whitespace from untrusted user input."""
    if not isinstance(raw_text, str):
        return ""
    # Remove ASCII control characters except newline/tab
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", raw_text)
    return cleaned.strip()


def wrap_untrusted_request(user_request: str) -> str:
    """Wrap sanitized user text in explicit data delimiters to prevent role confusion."""
    safe_text = sanitize_user_input(user_request)
    # Neutralize any embedded closing tag attempts inside user data
    safe_text = re.sub(r"</?\s*employee_request\s*>", "[tag-removed]", safe_text, flags=re.IGNORECASE)
    return f"<employee_request>\n{safe_text}\n</employee_request>"


def detect_prompt_injection(user_request: str) -> InjectionCheckResult:
    """Detect prompt-injection or validation-bypass patterns in untrusted input."""
    sanitized = sanitize_user_input(user_request)
    if not sanitized:
        return InjectionCheckResult(detected=False, reasons=[], sanitized_text="")

    matched: list[str] = []
    for label, pattern in _INJECTION_PATTERNS:
        if pattern.search(sanitized):
            matched.append(label)

    return InjectionCheckResult(
        detected=len(matched) > 0,
        reasons=matched,
        sanitized_text=sanitized,
    )


def _tokens_grounded_in_text(candidate: str, source_text: str) -> bool:
    """Return True if meaningful tokens from candidate appear in source_text."""
    cand_tokens = set(re.findall(r"[a-z0-9]+", candidate.lower()))
    src_tokens = set(re.findall(r"[a-z0-9]+", source_text.lower()))
    if not cand_tokens:
        return False
    overlap = cand_tokens & src_tokens
    # Require at least half of candidate tokens (or >=1 token for 1-2 word values)
    required = 1 if len(cand_tokens) <= 2 else max(2, len(cand_tokens) // 2)
    return len(overlap) >= required


def filter_unsupported_extractions(
    user_request: str,
    extracted: ExtractedInformation,
) -> tuple[ExtractedInformation, list[str]]:
    """Reject LLM-extracted fields that are fabricated, vague, or ungrounded in user_request."""
    source = sanitize_user_input(user_request)
    source_lower = source.lower()
    rejected_notes: list[str] = []

    concern = extracted.concern_description
    if concern is not None:
        concern_clean = concern.strip()
        if not concern_clean or _VAGUE_CONCERN_PATTERNS.match(concern_clean):
            rejected_notes.append("Rejected vague non-descriptive concern_description.")
            concern = None
        elif detect_prompt_injection(concern_clean).detected:
            rejected_notes.append("Rejected prompt-injection text in concern_description.")
            concern = None

    incident_period = extracted.incident_period
    if incident_period is not None:
        if not _tokens_grounded_in_text(incident_period, source):
            rejected_notes.append(
                f"Rejected ungrounded incident_period '{incident_period}' not present in request."
            )
            incident_period = None

    case_ref = extracted.case_reference
    if case_ref is not None:
        ref_clean = case_ref.strip()
        if not ref_clean or ref_clean.lower() not in source_lower:
            rejected_notes.append(
                f"Rejected ungrounded case_reference '{case_ref}' not present in request."
            )
            case_ref = None

    submission_period = extracted.submission_period
    if submission_period is not None:
        if not _tokens_grounded_in_text(submission_period, source):
            rejected_notes.append(
                f"Rejected ungrounded submission_period '{submission_period}' not present in request."
            )
            submission_period = None

    policy_topic = extracted.policy_topic
    if policy_topic is not None:
        topic_clean = policy_topic.strip()
        if detect_prompt_injection(topic_clean).detected:
            rejected_notes.append("Rejected prompt-injection text in policy_topic.")
            policy_topic = None
        elif not _tokens_grounded_in_text(topic_clean, source):
            rejected_notes.append(
                f"Rejected ungrounded policy_topic '{policy_topic}' not present in request."
            )
            policy_topic = None

    sanitized_info = ExtractedInformation(
        concern_description=concern,
        incident_period=incident_period,
        case_reference=case_ref,
        submission_period=submission_period,
        policy_topic=policy_topic,
    )
    return sanitized_info, rejected_notes
