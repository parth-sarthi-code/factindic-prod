"""Assemble EvidenceBundles preserving provenance and evidence type."""

from __future__ import annotations

from factindic.evidence.lexical_retrieval import retrieve_lexical_evidence
from factindic.schemas import EvidenceBundle, SummaryClaim, TextSegment


def align_claim_to_evidence(
    claim: SummaryClaim,
    source_segments: list[TextSegment],
    *,
    top_k: int = 3,
    min_score: float = 0.12,
) -> EvidenceBundle:
    """Align a single SummaryClaim to its best source EvidenceSpans."""
    spans = retrieve_lexical_evidence(
        claim,
        source_segments,
        top_k=top_k,
        min_score=min_score,
    )
    if not spans:
        evidence_type = "insufficient"
    elif len(spans) == 1 or spans[0].retrieval_score >= 0.5:
        evidence_type = "direct"
    else:
        evidence_type = "multi_sentence"

    return EvidenceBundle(
        claim_id=claim.claim_id,
        evidence=spans,
        evidence_type=evidence_type,
    )


def align_claims(
    claims: list[SummaryClaim],
    source_segments: list[TextSegment],
    *,
    top_k: int = 3,
    min_score: float = 0.12,
) -> list[EvidenceBundle]:
    """Align a list of SummaryClaims to source segments."""
    return [
        align_claim_to_evidence(
            claim, source_segments, top_k=top_k, min_score=min_score
        )
        for claim in claims
    ]
