"""Liquid AI d1-2B native System-One verifier adapter (Stage 1.7)."""

from __future__ import annotations

import time
from typing import Any

from factindic.schemas import (
    DecisionState,
    EvidenceBundle,
    LanguageCode,
    SummaryClaim,
)
from factindic.verification.verifier_base import VerifierOutput

_CHOICE_TO_DECISION: dict[str, DecisionState] = {
    "supported": DecisionState.SUPPORTED,
    "contradicted": DecisionState.CONTRADICTED,
    "insufficient_evidence": DecisionState.INSUFFICIENT_EVIDENCE,
    "uncertain": DecisionState.UNCERTAIN,
}

_VERDICT_QUESTION: dict[str, Any] = {
    "verdict": {
        "type": "choice",
        "instructions": (
            "Does the Source Evidence support the Summary Claim, contradict it, "
            "or lack sufficient information to decide?"
        ),
        "criteria": {
            "supported": "Every detail in the claim is directly entailed by the source evidence.",
            "contradicted": "The source evidence establishes something incompatible with the claim.",
            "insufficient_evidence": "The source evidence neither supports nor contradicts the claim.",
            "uncertain": "The evidence or claim is too ambiguous to decide reliably.",
        },
    }
}


class LiquidD1Verifier:
    """ClaimVerifier adapter for LiquidAI/d1-2B using its native system_one() API."""

    def __init__(
        self,
        model_id: str = "LiquidAI/d1-2B",
        revision: str | None = "a6bce774e6dde338dcc3036ceb5d91f78bf4c19e",
        device: str | None = None,
        model_instance: Any | None = None,
    ) -> None:
        self.model_id = model_id
        self.revision = revision
        self.device = device
        self._model = model_instance

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModel

        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float32 if self.device == "cpu" else torch.bfloat16
        self._model = AutoModel.from_pretrained(
            self.model_id,
            revision=self.revision,
            trust_remote_code=True,
            dtype=dtype,
        ).to(self.device)
        self._model.eval()

    @staticmethod
    def format_state(claim: SummaryClaim, evidence: EvidenceBundle) -> str:
        premise = "\n".join(span.text for span in evidence.evidence)
        return f"Source Evidence:\n{premise}\n\nSummary Claim:\n{claim.text}"

    @staticmethod
    def parse_raw_output(raw: Any) -> tuple[DecisionState, float | None, dict[str, Any]]:
        """Extract structured decision from d1 system_one() output without fabricating fields."""
        if not isinstance(raw, dict):
            return DecisionState.UNCERTAIN, None, {"error": "non_dict_output", "raw": repr(raw)}

        answers = raw.get("answers")
        if not isinstance(answers, dict):
            return DecisionState.UNCERTAIN, None, {"error": "missing_answers", "raw": raw}

        verdict = answers.get("verdict")
        if not isinstance(verdict, dict):
            return DecisionState.UNCERTAIN, None, {"error": "missing_verdict", "raw": raw}

        choice = verdict.get("choice")
        if not isinstance(choice, str) or choice.strip().lower() not in _CHOICE_TO_DECISION:
            return (
                DecisionState.UNCERTAIN,
                None,
                {"error": "invalid_choice", "choice": choice, "raw": raw},
            )

        decision = _CHOICE_TO_DECISION[choice.strip().lower()]
        # Preserve native confidence only if d1 explicitly provides a numeric score/confidence
        raw_conf = verdict.get("confidence")
        confidence: float | None = None
        if isinstance(raw_conf, (int, float)) and 0.0 <= float(raw_conf) <= 1.0:
            confidence = float(raw_conf)

        return decision, confidence, raw

    def verify(
        self,
        claim: SummaryClaim,
        evidence: EvidenceBundle,
        *,
        language: LanguageCode = LanguageCode.UNKNOWN,
    ) -> VerifierOutput:
        """Verify a claim against evidence using d1-2B's native system_one() interface."""
        if not evidence.evidence:
            return VerifierOutput(
                decision=DecisionState.INSUFFICIENT_EVIDENCE,
                model_id=self.model_id,
                backend_type="d1",
                probabilities=None,
                confidence=None,
                rationale=None,
                raw_output={"reason": "no_evidence_provided"},
                latency_ms=0.0,
            )

        self._ensure_loaded()
        state = self.format_state(claim, evidence)

        import torch

        if self.device == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        raw = self._model.system_one(state, _VERDICT_QUESTION)
        if self.device == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        decision, confidence, safe_raw = self.parse_raw_output(raw)
        return VerifierOutput(
            decision=decision,
            model_id=self.model_id,
            backend_type="d1",
            probabilities=None,
            confidence=confidence,
            rationale=None,
            raw_output=safe_raw,
            latency_ms=latency_ms,
        )
