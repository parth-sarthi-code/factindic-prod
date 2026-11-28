"""Layered verification decision engine (Stage E / Stage 1.6).

Implements the priority hierarchy:
1. Evidence validity (no evidence -> INSUFFICIENT_EVIDENCE)
2. Hard deterministic numeric/temporal checks (conflict -> CONTRADICTED, unsupported -> INSUFFICIENT_EVIDENCE)
3. Model-agnostic ClaimVerifier (NLI probabilities with margin abstention, or direct decision backend like d1)
4. Uncertainty abstention
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from factindic.schemas import (
    DecisionState,
    EvidenceBundle,
    LanguageCode,
    NLIScores,
    SummaryClaim,
    VerificationResult,
)
from factindic.verification.nli import NLIPredictor
from factindic.verification.numeric_check import check_numeric_consistency
from factindic.verification.temporal_check import check_temporal_consistency
from factindic.verification.verifier_base import ClaimVerifier, VerifierOutput


@dataclass
class DecisionConfig:
    entailment_min_prob: float = 0.55
    contradiction_min_prob: float = 0.55
    abstention_margin: float = 0.10
    min_confidence: float = 0.50
    require_evidence_for_support: bool = True


class _NLIPredictorAdapter:
    """Adapts a legacy NLIPredictor to the ClaimVerifier protocol."""

    def __init__(self, predictor: NLIPredictor) -> None:
        self._predictor = predictor

    def verify(
        self,
        claim: SummaryClaim,
        evidence: EvidenceBundle,
        *,
        language: LanguageCode = LanguageCode.UNKNOWN,
    ) -> VerifierOutput:
        premise = " ".join(span.text for span in evidence.evidence)
        t0 = time.perf_counter()
        scores = self._predictor.predict(premise, claim.text)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        mapping = {
            "entailment": DecisionState.SUPPORTED,
            "contradiction": DecisionState.CONTRADICTED,
            "neutral": DecisionState.INSUFFICIENT_EVIDENCE,
        }
        return VerifierOutput(
            decision=mapping.get(scores.label, DecisionState.UNCERTAIN),
            model_id=scores.model_id or "nli_predictor",
            backend_type="nli",
            probabilities=scores.probabilities,
            confidence=scores.probabilities.get(scores.label) if scores.probabilities else None,
            rationale=None,
            raw_output={"label": scores.label, "probabilities": scores.probabilities},
            latency_ms=latency_ms,
        )


class DecisionEngine:
    """Combines deterministic checks and a ClaimVerifier into VerificationResults."""

    def __init__(
        self,
        verifier: ClaimVerifier | None = None,
        *,
        nli_predictor: NLIPredictor | None = None,
        config: DecisionConfig | None = None,
    ) -> None:
        if verifier is not None:
            self.verifier: ClaimVerifier | None = verifier
        elif nli_predictor is not None:
            self.verifier = _NLIPredictorAdapter(nli_predictor)
        else:
            self.verifier = None
        self.config = config or DecisionConfig()

    def _build_nli_scores(self, out: VerifierOutput | None) -> NLIScores | None:
        if out is None or out.backend_type != "nli" or not out.probabilities:
            return None
        best_label = max(out.probabilities, key=lambda k: out.probabilities[k])
        return NLIScores(
            label=best_label,
            probabilities=out.probabilities,
            model_id=out.model_id,
        )

    def _resolve_verifier_decision(
        self, out: VerifierOutput
    ) -> tuple[DecisionState, str]:
        # NLI backend with 3-way probabilities: apply calibrated thresholds & margin
        if out.probabilities:
            p_ent = out.probabilities.get("entailment", 0.0)
            p_con = out.probabilities.get("contradiction", 0.0)
            p_neu = out.probabilities.get("neutral", 0.0)
            sorted_probs = sorted([p_ent, p_con, p_neu], reverse=True)
            margin = sorted_probs[0] - sorted_probs[1]

            if (
                p_con >= self.config.contradiction_min_prob
                and margin >= self.config.abstention_margin
            ):
                return DecisionState.CONTRADICTED, f"NLI contradiction (p={p_con:.2f})."
            if (
                p_ent >= self.config.entailment_min_prob
                and margin >= self.config.abstention_margin
            ):
                return (
                    DecisionState.SUPPORTED,
                    f"NLI entailment (p={p_ent:.2f}) with no deterministic conflicts.",
                )
            if (
                p_neu >= self.config.entailment_min_prob
                and margin >= self.config.abstention_margin
            ):
                return (
                    DecisionState.INSUFFICIENT_EVIDENCE,
                    f"NLI neutral (p={p_neu:.2f}): evidence does not establish claim.",
                )
            return (
                DecisionState.UNCERTAIN,
                f"Low NLI margin ({margin:.2f}): entail={p_ent:.2f}, neu={p_neu:.2f}, contra={p_con:.2f}.",
            )

        # Non-probabilistic backend (e.g., Liquid d1): respect native decision & optional confidence
        if out.confidence is not None and out.confidence < self.config.min_confidence:
            return (
                DecisionState.UNCERTAIN,
                f"{out.backend_type} confidence ({out.confidence:.2f}) below threshold ({self.config.min_confidence:.2f}).",
            )
        return out.decision, f"{out.backend_type} decision: {out.decision.value}."

    def verify_claim(
        self,
        claim: SummaryClaim,
        bundle: EvidenceBundle,
        *,
        reference_date: str | None = None,
    ) -> VerificationResult:
        """Evaluate a single SummaryClaim against its aligned EvidenceBundle."""
        evidence_texts = [span.text for span in bundle.evidence]
        reasons: list[str] = []

        # 1. Evidence validity
        if not evidence_texts and self.config.require_evidence_for_support:
            return VerificationResult(
                claim_id=claim.claim_id,
                evidence_quality="insufficient",
                decision=DecisionState.INSUFFICIENT_EVIDENCE,
                reasons=["No relevant source evidence was retrieved for this claim."],
                evidence_bundle=bundle,
            )

        # 2. Deterministic numeric and temporal checks
        num_status, num_reasons = check_numeric_consistency(claim.text, evidence_texts)
        temp_status, temp_reasons = check_temporal_consistency(
            claim.text, evidence_texts, reference_date=reference_date
        )
        reasons.extend(num_reasons)
        reasons.extend(temp_reasons)

        # 3. Verifier backend call
        v_out: VerifierOutput | None = None
        if self.verifier is not None and evidence_texts:
            v_out = self.verifier.verify(claim, bundle, language=claim.language)

        nli_scores = self._build_nli_scores(v_out)
        common_meta = {
            "nli": nli_scores,
            "verifier_backend": v_out.backend_type if v_out else None,
            "verifier_model_id": v_out.model_id if v_out else None,
            "verifier_confidence": v_out.confidence if v_out else None,
            "verifier_rationale": v_out.rationale if v_out else None,
            "verifier_raw_output": v_out.raw_output if v_out else {},
            "verifier_latency_ms": v_out.latency_ms if v_out else None,
            "numeric_check": num_status,
            "temporal_check": temp_status,
            "evidence_quality": bundle.evidence_type,
            "evidence_bundle": bundle,
        }

        if num_status == "conflict" or temp_status == "conflict":
            return VerificationResult(
                claim_id=claim.claim_id,
                decision=DecisionState.CONTRADICTED,
                reasons=reasons,
                **common_meta,
            )

        if temp_status == "ambiguous":
            return VerificationResult(
                claim_id=claim.claim_id,
                decision=DecisionState.UNCERTAIN,
                reasons=reasons,
                **common_meta,
            )

        if num_status == "unsupported" or temp_status == "unsupported":
            return VerificationResult(
                claim_id=claim.claim_id,
                decision=DecisionState.INSUFFICIENT_EVIDENCE,
                reasons=reasons,
                **common_meta,
            )

        if v_out is None:
            return VerificationResult(
                claim_id=claim.claim_id,
                decision=DecisionState.UNCERTAIN,
                reasons=reasons + ["No verifier backend configured; abstaining."],
                **common_meta,
            )

        decision, v_reason = self._resolve_verifier_decision(v_out)
        return VerificationResult(
            claim_id=claim.claim_id,
            decision=decision,
            reasons=reasons + [v_reason],
            **common_meta,
        )
