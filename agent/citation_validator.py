"""Programmatic citation validation against synthetic policy files and MCP results."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from agent.config import PROJECT_ROOT
from agent.schemas import PolicyReference

_POLICY_ID_PATTERN = re.compile(r"\bPOL-\d+\b", re.IGNORECASE)
_POLICY_FILE_PATTERN = re.compile(r"\b[A-Za-z0-9_-]+\.md\b", re.IGNORECASE)
_EXCERPT_HEADING_PREFIX = re.compile(r"^\[[^\]]+\]\s*")


@dataclass(frozen=True)
class CitationValidationResult:
    """Result of programmatically validating citations in generated output."""

    is_valid: bool
    invalid_policy_ids: list[str] = field(default_factory=list)
    invalid_filenames: list[str] = field(default_factory=list)
    valid_policy_ids_cited: list[str] = field(default_factory=list)


def _normalize_for_grounding(text: str) -> str:
    stripped = re.sub(r"[*`]+", "", text)
    return re.sub(r"\s+", " ", stripped).strip().lower()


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
        # Prevent path traversal or unexpected directories
        if Path(ref.source_filename).name != ref.source_filename or "/" in ref.source_filename or "\\" in ref.source_filename:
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

        # Strip formatting wrapper (`[Heading] ...`) before checking excerpt grounding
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
