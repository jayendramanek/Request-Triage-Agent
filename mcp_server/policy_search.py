"""Lightweight hybrid policy retrieval over synthetic Markdown policy documents."""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Standard English stop words + generic policy meta-terms so out-of-scope
# queries like "international relocation reimbursement policy" do not falsely
# match solely on words such as "policy" or "company".
ENGLISH_STOP_WORDS = frozenset(
    {
        "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
        "any", "are", "as", "at", "be", "because", "been", "before", "being", "below",
        "between", "both", "but", "by", "can", "could", "did", "do", "does", "doing",
        "down", "during", "each", "few", "for", "from", "further", "had", "has", "have",
        "having", "he", "her", "here", "hers", "herself", "him", "himself", "his", "how",
        "i", "if", "in", "into", "is", "it", "its", "itself", "just", "me", "more",
        "most", "my", "myself", "no", "nor", "not", "now", "of", "off", "on", "once",
        "only", "or", "other", "our", "ours", "ourselves", "out", "over", "own", "same",
        "she", "should", "so", "some", "such", "than", "that", "the", "their", "theirs",
        "them", "themselves", "then", "there", "these", "they", "this", "those",
        "through", "to", "too", "under", "until", "up", "very", "was", "we", "were",
        "what", "when", "where", "which", "while", "who", "whom", "why", "will", "with",
        "would", "you", "your", "yours", "yourself", "yourselves",
    }
)

GENERIC_QUERY_TERMS = frozenset(
    {
        "policy",
        "policies",
        "company",
        "companys",
        "organization",
        "organizational",
        "employee",
        "employees",
        "question",
        "help",
        "need",
        "want",
        "know",
        "tell",
        "say",
        "says",
        "apply",
        "applies",
        "applicable",
        "rule",
        "rules",
        "matter",
        "regarding",
    }
)

STOP_WORDS = ENGLISH_STOP_WORDS | GENERIC_QUERY_TERMS

CATEGORY_POLICY_HINTS: dict[str, set[str]] = {
    "new_request": {"POL-001", "POL-004"},
    "existing_case_follow_up": {"POL-002"},
    "policy_guidance": {"POL-001", "POL-003", "POL-004"},
}

DEFAULT_POLICIES_DIR = Path(__file__).resolve().parent.parent / "policies"


@dataclass(frozen=True)
class PolicySection:
    """Represents a searchable section parsed from a synthetic policy document."""

    policy_id: str
    policy_title: str
    source_filename: str
    section_heading: str
    content: str

    @property
    def searchable_text(self) -> str:
        return f"{self.policy_title} {self.section_heading} {self.content}"


def _ordered_tokens(text: str) -> list[str]:
    """Extract normalized meaningful tokens in order while preserving unigrams."""
    raw_tokens = re.findall(r"[a-z0-9]+", text.lower())
    tokens: list[str] = []
    for tok in raw_tokens:
        if len(tok) < 3 or tok in STOP_WORDS:
            continue
        # Light plural normalization so "conflicts" matches "conflict"
        if tok.endswith("s") and len(tok) > 4 and not tok.endswith("ss"):
            tokens.append(tok[:-1])
        else:
            tokens.append(tok)
    return tokens


def _ngrams(tokens: list[str]) -> list[str]:
    """Build unigrams and bigrams for TF-IDF similarity scoring."""
    grams = list(tokens)
    for i in range(len(tokens) - 1):
        grams.append(f"{tokens[i]} {tokens[i + 1]}")
    return grams


def _parse_policy_metadata(raw_text: str, filename: str) -> tuple[str, str]:
    """Extract Policy ID and Policy Title from a Markdown policy file."""
    id_match = re.search(r"\*\*Policy ID:\*\*\s*([A-Z0-9-]+)", raw_text)
    title_match = re.search(r"\*\*Policy Title:\*\*\s*(.+)", raw_text)
    h1_match = re.search(r"^#\s+(.+)$", raw_text, flags=re.MULTILINE)

    policy_id = id_match.group(1).strip() if id_match else filename.upper()
    if title_match:
        policy_title = title_match.group(1).strip()
    elif h1_match:
        policy_title = h1_match.group(1).strip()
    else:
        policy_title = filename.replace("_", " ").replace(".md", "").title()

    return policy_id, policy_title


def _is_metadata_only(body: str) -> bool:
    """Return True if a section contains only the document title/metadata bullets."""
    meaningful = [
        line.strip()
        for line in body.splitlines()
        if line.strip()
        and not line.strip().startswith("# ")
        and "**Policy ID:**" not in line
        and "**Policy Title:**" not in line
        and "**Version:**" not in line
    ]
    return len(meaningful) == 0


def _split_into_sections(
    raw_text: str,
    policy_id: str,
    policy_title: str,
    filename: str,
) -> list[PolicySection]:
    """Split a Markdown policy document into heading-level sections."""
    lines = raw_text.splitlines()
    sections: list[PolicySection] = []
    current_heading = "Overview"
    current_lines: list[str] = []

    for line in lines:
        heading_match = re.match(r"^##\s+(.+)$", line.strip())
        if heading_match:
            body = "\n".join(current_lines).strip()
            if body and not _is_metadata_only(body):
                sections.append(
                    PolicySection(
                        policy_id=policy_id,
                        policy_title=policy_title,
                        source_filename=filename,
                        section_heading=current_heading,
                        content=body,
                    )
                )
            current_heading = heading_match.group(1).strip()
            current_lines = []
        else:
            current_lines.append(line)

    trailing_body = "\n".join(current_lines).strip()
    if trailing_body and not _is_metadata_only(trailing_body):
        sections.append(
            PolicySection(
                policy_id=policy_id,
                policy_title=policy_title,
                source_filename=filename,
                section_heading=current_heading,
                content=trailing_body,
            )
        )

    return sections


def _build_excerpt(section: PolicySection, max_chars: int = 420) -> str:
    """Format a concise, faithful excerpt directly from the policy section text."""
    clean_text = re.sub(r"\s+", " ", section.content).strip()
    excerpt = f"[{section.section_heading}] {clean_text}"
    if len(excerpt) <= max_chars:
        return excerpt
    truncated = excerpt[: max_chars - 3].rsplit(" ", 1)[0]
    return f"{truncated}..."


def _cosine_similarity(vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
    """Compute cosine similarity between two sparse TF-IDF vectors."""
    if not vec_a or not vec_b:
        return 0.0
    if len(vec_a) > len(vec_b):
        vec_a, vec_b = vec_b, vec_a
    dot = sum(val * vec_b[term] for term, val in vec_a.items() if term in vec_b)
    if dot == 0.0:
        return 0.0
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class HybridPolicyRetriever:
    """Hybrid keyword + TF-IDF cosine similarity retriever for synthetic policies."""

    def __init__(
        self,
        policies_dir: Path | str | None = None,
        min_score: float = 0.15,
    ) -> None:
        self.policies_dir = Path(policies_dir) if policies_dir else DEFAULT_POLICIES_DIR
        self.min_score = min_score
        self.sections: list[PolicySection] = []
        self._section_tokens: list[set[str]] = []
        self._idf: dict[str, float] = {}
        self._section_vectors: list[dict[str, float]] = []
        self._load_policies()

    def _compute_tfidf_vector(self, terms: list[str]) -> dict[str, float]:
        counts = Counter(terms)
        return {
            term: tf * self._idf[term]
            for term, tf in counts.items()
            if term in self._idf
        }

    def _load_policies(self) -> None:
        if not self.policies_dir.exists() or not self.policies_dir.is_dir():
            raise FileNotFoundError(f"Policies directory not found: {self.policies_dir}")

        md_files = sorted(self.policies_dir.glob("*.md"))
        if not md_files:
            raise FileNotFoundError(f"No Markdown policy files found in: {self.policies_dir}")

        loaded_sections: list[PolicySection] = []
        for path in md_files:
            raw_text = path.read_text(encoding="utf-8")
            policy_id, policy_title = _parse_policy_metadata(raw_text, path.name)
            loaded_sections.extend(
                _split_into_sections(raw_text, policy_id, policy_title, path.name)
            )

        self.sections = loaded_sections
        ordered_per_section = [_ordered_tokens(sec.searchable_text) for sec in self.sections]
        self._section_tokens = [set(toks) for toks in ordered_per_section]
        ngram_docs = [_ngrams(toks) for toks in ordered_per_section]

        n_docs = len(ngram_docs)
        df_counts: Counter[str] = Counter()
        for doc_grams in ngram_docs:
            df_counts.update(set(doc_grams))

        self._idf = {
            term: math.log((1.0 + n_docs) / (1.0 + df)) + 1.0
            for term, df in df_counts.items()
        }
        self._section_vectors = [self._compute_tfidf_vector(doc) for doc in ngram_docs]
        logger.info("Loaded %d policy sections from %d files.", len(self.sections), len(md_files))

    def search(
        self,
        query: str,
        category: str = "",
        max_results: int = 3,
    ) -> list[dict[str, Any]]:
        """Search policy sections and return top matching policy passages."""
        if not isinstance(query, str) or not query.strip():
            return []

        if max_results <= 0 or not self.sections:
            return []

        query_ordered = _ordered_tokens(query.strip())
        query_tokens = set(query_ordered)
        if not query_tokens:
            return []

        query_vector = self._compute_tfidf_vector(_ngrams(query_ordered))
        category_key = (category or "").strip()
        preferred_ids = CATEGORY_POLICY_HINTS.get(category_key, set())

        scored_candidates: list[tuple[float, PolicySection]] = []
        for idx, section in enumerate(self.sections):
            tfidf_score = _cosine_similarity(query_vector, self._section_vectors[idx])
            overlap = query_tokens & self._section_tokens[idx]
            keyword_score = len(overlap) / len(query_tokens)

            # Require real lexical and TF-IDF grounding before any category tie-break
            base_score = (0.60 * tfidf_score) + (0.40 * keyword_score)
            if base_score < self.min_score or len(overlap) == 0:
                continue

            final_score = base_score + (0.05 if section.policy_id in preferred_ids else 0.0)
            scored_candidates.append((final_score, section))

        # Keep the single best section per policy document to maximize breadth of evidence
        best_per_policy: dict[str, tuple[float, PolicySection]] = {}
        for score, section in scored_candidates:
            existing = best_per_policy.get(section.policy_id)
            if existing is None or score > existing[0]:
                best_per_policy[section.policy_id] = (score, section)

        ranked = sorted(best_per_policy.values(), key=lambda item: item[0], reverse=True)[:max_results]

        return [
            {
                "policy_id": sec.policy_id,
                "policy_title": sec.policy_title,
                "relevant_excerpt": _build_excerpt(sec),
                "source_filename": sec.source_filename,
                "relevance_score": round(score, 4),
            }
            for score, sec in ranked
        ]
