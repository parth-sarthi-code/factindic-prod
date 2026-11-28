"""Enhanced modular evidence retrieval justified by Stage 1.8 failure analysis.

Improvements over baseline lexical retrieval:
1. Lightweight secondary token stem/prefix normalization (e.g. admissions/admission,
   delivered/deliveries) without mutating original source text or offsets.
2. Temporal expression overlap boost (matching months, years, and Hindi/English
   relative time equivalents like 'agle mahine' <-> 'next month').
"""

from __future__ import annotations

import re

from factindic.extraction.numbers import extract_numbers
from factindic.extraction.temporal import extract_temporal_expressions
from factindic.language.normalization import normalize_text
from factindic.schemas import EvidenceSpan, SummaryClaim, TextSegment

_TOKEN_RE = re.compile(r"[\w\u0900-\u097F]+", re.UNICODE)

_STOPWORDS = frozenset(
    {
        "the", "a", "an", "is", "are", "was", "were", "be", "been",
        "in", "on", "at", "to", "for", "of", "and", "or", "that",
        "this", "it", "with", "by", "from", "as",
        "है", "हैं", "था", "थी", "थे", "को", "का", "की", "के",
        "में", "से", "पर", "और", "यह", "वह", "ने", "एक",
    }
)

_TEMPORAL_ALIASES: dict[str, str] = {
    "next month": "rel_next_month",
    "agle mahine": "rel_next_month",
    "अगले महीने": "rel_next_month",
    "next year": "rel_next_year",
    "agle saal": "rel_next_year",
    "अगले साल": "rel_next_year",
    "अगले वर्ष": "rel_next_year",
    "next week": "rel_next_week",
    "agle hafte": "rel_next_week",
    "अगले हफ्ते": "rel_next_week",
    "अगले सप्ताह": "rel_next_week",
}


def _stem_token(tok: str) -> str:
    low = tok.lower()
    if not low.isascii() or len(low) <= 4:
        return low
    for suffix in ("ies", "ing", "ed", "es", "s"):
        if low.endswith(suffix) and len(low) - len(suffix) >= 4:
            return low[: -len(suffix)]
    return low


def _normalized_tokens(text: str) -> set[str]:
    norm = normalize_text(text)
    return {
        _stem_token(tok)
        for tok in _TOKEN_RE.findall(norm)
        if tok.lower() not in _STOPWORDS and len(tok) > 1
    }


def _temporal_keys(text: str) -> set[str]:
    keys: set[str] = set()
    for t in extract_temporal_expressions(text):
        low = t.surface_form.lower()
        keys.add(_TEMPORAL_ALIASES.get(low, low))
    return keys


def retrieve_enhanced_evidence(
    claim: SummaryClaim,
    source_segments: list[TextSegment],
    *,
    top_k: int = 3,
    min_score: float = 0.12,
) -> list[EvidenceSpan]:
    """Rank source segments with secondary stem normalization + numeric/temporal boosts."""
    claim_tokens = _normalized_tokens(claim.text)
    claim_numbers = {num.normalized_value for num in extract_numbers(claim.text)}
    claim_temporals = _temporal_keys(claim.text)

    scored: list[EvidenceSpan] = []
    for seg in source_segments:
        seg_tokens = _normalized_tokens(seg.text)
        if not seg_tokens or not claim_tokens:
            continue

        overlap = len(claim_tokens & seg_tokens)
        lexical_score = overlap / max(1, len(claim_tokens))

        seg_numbers = {num.normalized_value for num in extract_numbers(seg.text)}
        numeric_hit = bool(claim_numbers and (claim_numbers & seg_numbers))

        seg_temporals = _temporal_keys(seg.text)
        temporal_hit = bool(claim_temporals and (claim_temporals & seg_temporals))

        score = lexical_score + (0.35 if numeric_hit else 0.0) + (0.20 if temporal_hit else 0.0)
        if numeric_hit:
            match_type = "exact_numeric"
        elif temporal_hit:
            match_type = "temporal"
        else:
            match_type = "lexical"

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
