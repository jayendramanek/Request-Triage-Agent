"""Programmatic citation and factual-grounding validation against synthetic policies."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from agent.config import PROJECT_ROOT
from agent.schemas import PolicyReference

_POLICY_ID_PATTERN = re.compile(r"\bPOL-\d+\b", re.IGNORECASE)
_POLICY_FILE_PATTERN = re.compile(r"\b[A-Za-z0-9_-]+\.md\b", re.IGNORECASE)
_EXCERPT_HEADING_PREFIX = re.compile(r"^\[[^\]]+\]\s*")
_CASE_REF_PATTERN = re.compile(r"\b(?:CASE|REQ)-[A-Z0-9-]+\b", re.IGNORECASE)
_NUMBER_OR_CURRENCY_PATTERN = re.compile(r"(?:\$\s*\d[\d,]*(?:\.\d+)?|\b\d[\d,]*(?:\.\d+)?%?)")

_STOP_AND_FRAMING_WORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "because", "been", "before", "by",
        "can", "could", "do", "does", "for", "from", "has", "have", "if", "in", "into",
        "is", "it", "its", "may", "must", "no", "not", "of", "on", "or", "should",
        "so", "such", "that", "the", "their", "them", "then", "there", "these", "they",
        "this", "to", "under", "was", "were", "what", "when", "where", "which", "who",
        "will", "with", "would", "you", "your",
        # Standard advisory / triage boilerplate words
        "advisory", "recommendation", "recommended", "reasoning", "decision", "business",
        "final", "policy", "policies", "employee", "employees", "please", "review",
        "reviewer", "human", "clarification", "consult", "escalate", "submit", "new",
        "follow", "following", "existing", "case", "request", "guidance", "report",
        "reported", "reporting", "concern", "concerns", "details", "approximate",
        "period", "reference", "provided", "retrieved", "available", "synthetic",
        "excerpt", "excerpts", "sufficient", "insufficient", "based", "stated",
        "outlined", "according", "says", "stating", "using", "via", "through",
        "need", "needed", "action", "path", "process", "procedure", "applicable",
        "general", "specific", "information", "fully", "cannot", "determine",
        "directly", "address", "addressed", "confirm", "confirming", "appropriate",
    }
)


@dataclass(frozen=True)
class CitationValidationResult:
    """Result of programmatically validating citations in generated output."""

    is_valid: bool
    invalid_policy_ids: list[str] = field(default_factory=list)
    invalid_filenames: list[str] = field(default_factory=list)
    valid_policy_ids_cited: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class FactualGroundingResult:
    """Result of checking whether recommendation claims are grounded in retrieved excerpts."""

    is_grounded: bool
    ungrounded_numbers: list[str] = field(default_factory=list)
    ungrounded_terms: list[str] = field(default_factory=list)
    grounding_ratio: float = 1.0
    reason: str | None = None


def _normalize_for_grounding(text: str) -> str:
    stripped = re.sub(r"[*`]+", "", text)
    return re.sub(r"\s+", " ", stripped).strip().lower()


def _extract_numbers_and_amounts(text: str) -> set[str]:
    """Extract numeric/currency claims excluding Policy IDs, Case IDs, and filenames."""
    cleaned = _POLICY_ID_PATTERN.sub(" ", text)
    cleaned = _CASE_REF_PATTERN.sub(" ", cleaned)
    cleaned = _POLICY_FILE_PATTERN.sub(" ", cleaned)
    return {
        re.sub(r"\s+", "", m.group(0)).lower()
        for m in _NUMBER_OR_CURRENCY_PATTERN.finditer(cleaned)
    }


def _content_tokens(text: str) -> set[str]:
    """Extract meaningful domain tokens excluding stopwords and triage boilerplate."""
    cleaned = _POLICY_ID_PATTERN.sub(" ", text)
    cleaned = _CASE_REF_PATTERN.sub(" ", cleaned)
    cleaned = _POLICY_FILE_PATTERN.sub(" ", cleaned)
    tokens: set[str] = set()
    for tok in re.findall(r"[a-z]+", cleaned.lower()):
        if len(tok) < 3 or tok in _STOP_AND_FRAMING_WORDS:
            continue
        if tok.endswith("s") and len(tok) > 4 and not tok.endswith("ss"):
            tok = tok[:-1]
        if tok not in _STOP_AND_FRAMING_WORDS:
            tokens.add(tok)
    return tokens


def verify_mcp_references(
    references: list[PolicyReference],
    policies_dir: Path | None = None,
) -> tuple[list[PolicyReference], list[str]]:
    """Verify MCP-returned PolicyReference objects against real files in policies_dir.

    Ensures source filenames exist inside policies_dir, Policy IDs match file headers,
    and excerpts match actual document content.
    """
    base_dir = (policies_dir or (PROJECT_ROOT / "policies")).resolve()
    verified: list[PolicyReference] = []
    rejection_reasons: list[str] = []

    for ref in references:
        if (
            Path(ref.source_filename).name != ref.source_filename
            or "/" in ref.source_filename
            or "\\" in ref.source_filename
        ):
            rejection_reasons.append(f"Unsafe source filename '{ref.source_filename}'.")
            continue

        file_path = (base_dir / ref.source_filename).resolve()
        if not file_path.exists() or not file_path.is_file() or file_path.parent != base_dir:
            rejection_reasons.append(
                f"Source file '{ref.source_filename}' does not exist in policies directory."
            )
            continue

        raw_text = file_path.read_text(encoding="utf-8")
        id_match = re.search(r"\*\*Policy ID:\*\*\s*([A-Z0-9-]+)", raw_text)
        expected_id = id_match.group(1).strip() if id_match else ""
        if expected_id and ref.policy_id.strip().upper() != expected_id.upper():
            rejection_reasons.append(
                f"Policy ID mismatch for '{ref.source_filename}': expected {expected_id}, got {ref.policy_id}."
            )
            continue

        excerpt_body = _EXCERPT_HEADING_PREFIX.sub("", ref.relevant_excerpt).strip()
        if excerpt_body.endswith("..."):
            excerpt_body = excerpt_body[:-3].strip()

        norm_doc = _normalize_for_grounding(raw_text)
        norm_excerpt = _normalize_for_grounding(excerpt_body)
        if not norm_excerpt or norm_excerpt not in norm_doc:
            rejection_reasons.append(
                f"Excerpt for {ref.policy_id} ({ref.source_filename}) could not be verified in source document."
            )
            continue

        verified.append(ref)

    return verified, rejection_reasons


def validate_output_citations(
    texts: list[str],
    allowed_references: list[PolicyReference],
) -> CitationValidationResult:
    """Programmatically verify that all policy IDs and filenames cited in text were returned by MCP."""
    combined = "\n".join(t for t in texts if t)
    allowed_ids = {ref.policy_id.strip().upper() for ref in allowed_references}
    allowed_files = {ref.source_filename.strip().lower() for ref in allowed_references}

    cited_ids = {m.group(0).upper() for m in _POLICY_ID_PATTERN.finditer(combined)}
    cited_files = {m.group(0).lower() for m in _POLICY_FILE_PATTERN.finditer(combined)}

    invalid_ids = sorted(cid for cid in cited_ids if cid not in allowed_ids)
    invalid_files = sorted(cf for cf in cited_files if cf not in allowed_files)
    valid_ids = sorted(cid for cid in cited_ids if cid in allowed_ids)

    return CitationValidationResult(
        is_valid=(len(invalid_ids) == 0 and len(invalid_files) == 0),
        invalid_policy_ids=invalid_ids,
        invalid_filenames=invalid_files,
        valid_policy_ids_cited=valid_ids,
    )


def _split_sentences(text: str) -> list[str]:
    """Split generated text into non-empty sentences for per-claim grounding checks."""
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


def _references_for_sentence(
    sentence: str,
    allowed_references: list[PolicyReference],
) -> list[PolicyReference]:
    """Return the specific cited PolicyReferences if a sentence names POL-XXX or *.md, else all."""
    cited_ids = {m.group(0).upper() for m in _POLICY_ID_PATTERN.finditer(sentence)}
    cited_files = {m.group(0).lower() for m in _POLICY_FILE_PATTERN.finditer(sentence)}
    if not cited_ids and not cited_files:
        return allowed_references
    matched = [
        ref
        for ref in allowed_references
        if ref.policy_id.upper() in cited_ids or ref.source_filename.lower() in cited_files
    ]
    return matched if matched else allowed_references


def validate_factual_grounding(
    recommendation: str,
    allowed_references: list[PolicyReference],
    user_request: str = "",
    reasoning: str = "",
) -> FactualGroundingResult:
    """Verify every factual claim sentence against retrieved excerpts and user request.

    Checks:
    1. Numeric/monetary/timeline claims across recommendation and reasoning.
    2. Sentence-by-sentence domain-term grounding against either the specifically cited
       policy reference(s) in that sentence or the full retrieved reference set.
    """
    if not allowed_references:
        return FactualGroundingResult(
            is_grounded=False,
            grounding_ratio=0.0,
            reason="No verified policy references exist to support factual claims.",
        )

    all_evidence_text = " ".join(
        f"{ref.policy_title} {ref.relevant_excerpt}" for ref in allowed_references
    )
    full_allowed_corpus = f"{all_evidence_text} {user_request}"

    # 1. Numeric / monetary / timeline grounding check across recommendation + reasoning
    rec_numbers = _extract_numbers_and_amounts(f"{recommendation} {reasoning}")
    allowed_numbers = _extract_numbers_and_amounts(full_allowed_corpus)
    ungrounded_nums = sorted(num for num in rec_numbers if num not in allowed_numbers)
    if ungrounded_nums:
        return FactualGroundingResult(
            is_grounded=False,
            ungrounded_numbers=ungrounded_nums,
            grounding_ratio=0.0,
            reason=(
                "Generated output introduced unsupported numeric/timeline claim(s) "
                f"not found in retrieved policy excerpts: {', '.join(ungrounded_nums)}."
            ),
        )

    # 2. Per-sentence factual grounding check against cited passage(s)
    sentences = _split_sentences(recommendation)
    min_ratio = 1.0
    for sentence in sentences:
        sent_tokens = _content_tokens(sentence)
        if len(sent_tokens) < 3:
            continue

        target_refs = _references_for_sentence(sentence, allowed_references)
        target_evidence = " ".join(
            f"{ref.policy_title} {ref.relevant_excerpt}" for ref in target_refs
        )
        sent_corpus = f"{target_evidence} {user_request}"
        allowed_tokens = _content_tokens(sent_corpus)
        raw_allowed_words = set(re.findall(r"[a-z]+", sent_corpus.lower()))

        grounded = {
            tok for tok in sent_tokens if tok in allowed_tokens or tok in raw_allowed_words
        }
        ungrounded_terms = sorted(sent_tokens - grounded)
        ratio = len(grounded) / len(sent_tokens)
        min_ratio = min(min_ratio, ratio)

        if ratio < 0.45:
            return FactualGroundingResult(
                is_grounded=False,
                ungrounded_terms=ungrounded_terms,
                grounding_ratio=round(ratio, 3),
                reason=(
                    "Claim sentence relies on domain terms not supported by the cited "
                    f"policy passage ({', '.join(ungrounded_terms[:5])})."
                ),
            )

    return FactualGroundingResult(
        is_grounded=True,
        grounding_ratio=round(min_ratio, 3),
    )
