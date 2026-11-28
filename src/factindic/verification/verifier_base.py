"""Model-agnostic claim verifier protocol and output schema (Stage 1.6)."""

from __future__ import annotations

from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

from factindic.schemas import DecisionState, EvidenceBundle, LanguageCode, SummaryClaim


class VerifierOutput(BaseModel):
    """Backend-agnostic output from a claim verifier (NLI, Liquid d1, etc.).

    Backends must not fabricate probabilities or rationales they do not produce.
    """

    decision: DecisionState
    model_id: str
    backend_type: Literal["nli", "d1", "custom"]
    probabilities: dict[str, float] | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    rationale: str | None = None
    raw_output: dict[str, Any] = Field(default_factory=dict)
    latency_ms: float | None = None


class ClaimVerifier(Protocol):
    """Shared interface for all claim-evidence verification backends."""

    def verify(
        self,
        claim: SummaryClaim,
        evidence: EvidenceBundle,
        *,
        language: LanguageCode = LanguageCode.UNKNOWN,
    ) -> VerifierOutput:
        ...
