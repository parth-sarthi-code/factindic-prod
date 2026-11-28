"""Lexical and numeric/entity-aware evidence retrieval over source segments."""

from __future__ import annotations

import re

from factindic.extraction.numbers import extract_numbers
from factindic.schemas import EvidenceSpan, SummaryClaim, TextSegment

_TOKEN_RE = re.compile(r"[\w\u0900-\u097F]+", re.UNICODE)

_STOPWORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "in",
        "on",
        "at",
        "to",
        "for",
        "of",
        "and",
        "or",
        "that",
        "this",
        "it",
        "with",
        "by",
        "from",
        "as",
        "है",
        "हैं",
        "था",
        "थी",
        "थे",
        "को",
        "का",
        "की",
        "के",
        "में",
        "से",
        "पर",
        "और",
        "यह",
        "वह",
        "ने",
        "एक",
    }
)


def _content_tokens(text: str) -> set[str]:
    return {
        tok.lower()
        for tok in _TOKEN_RE.findall(text)
        if tok.lower() not in _STOPWORDS and len(tok) > 1
    }


def retrieve_lexical_evidence(
    claim: SummaryClaim,
    source_segments: list[TextSegment],
    *,
    top_k: int = 3,
    min_score: float = 0.12,
) -> list[EvidenceSpan]:
    """Rank source segments by exact numeric match + lexical content overlap."""
    claim_tokens = _content_tokens(claim.text)
    claim_numbers = {num.normalized_value for num in extract_numbers(claim.text)}

    scored: list[EvidenceSpan] = []
    for seg in source_segments:
        seg_tokens = _content_tokens(seg.text)
        if not seg_tokens or not claim_tokens:
            continue

        overlap = len(claim_tokens & seg_tokens)
        lexical_score = overlap / max(1, len(claim_tokens))

        seg_numbers = {num.normalized_value for num in extract_numbers(seg.text)}
        numeric_hit = bool(claim_numbers and (claim_numbers & seg_numbers))
        score = lexical_score + (0.35 if numeric_hit else 0.0)
        match_type = "exact_numeric" if numeric_hit else "lexical"

        if score >= min_score:
            scored.append(
                EvidenceSpan(
                    segment_id=seg.segment_id,
                    text=seg.text,
                    start_char=seg.start_char,
                    end_char=seg.end_char,
                    retrieval_score=round(min(1.0, score), 4),
                    match_type=match_type,
                )
            )

    scored.sort(key=lambda item: item.retrieval_score, reverse=True)
    return scored[:top_k]
