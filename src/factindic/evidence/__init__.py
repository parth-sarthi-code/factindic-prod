"""Evidence retrieval and claim-to-source alignment."""

from factindic.evidence.alignment import align_claim_to_evidence, align_claims
from factindic.evidence.lexical_retrieval import retrieve_lexical_evidence

__all__ = [
    "align_claim_to_evidence",
    "align_claims",
    "retrieve_lexical_evidence",
]
