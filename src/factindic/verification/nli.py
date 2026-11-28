"""NLI verification wrapper with explicit id2label inspection."""

from __future__ import annotations

import time
from typing import Protocol

from factindic.schemas import (
    DecisionState,
    EvidenceBundle,
    LanguageCode,
    NLIScores,
    SummaryClaim,
)
from factindic.verification.verifier_base import VerifierOutput


class NLIPredictor(Protocol):
    """Protocol for NLI predictors (real HuggingFace or test doubles)."""

    def predict(self, premise: str, hypothesis: str) -> NLIScores:
        ...


_NLI_TO_DECISION: dict[str, DecisionState] = {
    "entailment": DecisionState.SUPPORTED,
    "contradiction": DecisionState.CONTRADICTED,
    "neutral": DecisionState.INSUFFICIENT_EVIDENCE,
}


class TransformersNLI:
    """Lazy-loaded HuggingFace sequence-classification NLI verifier."""

    def __init__(
        self,
        model_id: str = "MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli",
        revision: str | None = "0a71e92a985b6e1ad1828cf67ce9c459639c1dca",
        device: str | None = None,
        max_length: int = 512,
        local_files_only: bool = False,
    ) -> None:
        self.model_id = model_id
        self.revision = revision
        self.device = device
        self.max_length = max_length
        self.local_files_only = local_files_only
        self._tokenizer = None
        self._model = None
        self._id2label: dict[int, str] = {}

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_id, revision=self.revision, local_files_only=self.local_files_only
        )
        self._model = AutoModelForSequenceClassification.from_pretrained(
            self.model_id, revision=self.revision, local_files_only=self.local_files_only
        )
        self._model.to(self.device)
        self._model.eval()

        raw_map = self._model.config.id2label
        self._id2label = {
            int(idx): str(label).lower() for idx, label in raw_map.items()
        }

    def predict(self, premise: str, hypothesis: str) -> NLIScores:
        """Predict entailment / neutral / contradiction probabilities."""
        import torch

        self._ensure_loaded()
        assert self._tokenizer is not None and self._model is not None

        inputs = self._tokenizer(
            premise,
            hypothesis,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            logits = self._model(**inputs).logits[0]
            probs = torch.softmax(logits, dim=-1).tolist()

        prob_map = {
            self._id2label[idx]: round(float(prob), 6)
            for idx, prob in enumerate(probs)
        }
        best_label = max(prob_map, key=lambda k: prob_map[k])
        return NLIScores(
            label=best_label,
            probabilities=prob_map,
            model_id=self.model_id,
        )

    def verify(
        self,
        claim: SummaryClaim,
        evidence: EvidenceBundle,
        *,
        language: LanguageCode = LanguageCode.UNKNOWN,
    ) -> VerifierOutput:
        """ClaimVerifier-compatible entry point preserving raw NLI probabilities."""
        evidence_texts = [span.text for span in evidence.evidence]
        if not evidence_texts:
            return VerifierOutput(
                decision=DecisionState.INSUFFICIENT_EVIDENCE,
                model_id=self.model_id,
                backend_type="nli",
                probabilities=None,
                confidence=None,
                rationale=None,
                raw_output={"reason": "no_evidence_provided"},
                latency_ms=0.0,
            )

        premise = " ".join(evidence_texts)
        t0 = time.perf_counter()
        scores = self.predict(premise, claim.text)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        decision = _NLI_TO_DECISION.get(scores.label, DecisionState.UNCERTAIN)
        confidence = scores.probabilities.get(scores.label) if scores.probabilities else None
        return VerifierOutput(
            decision=decision,
            model_id=self.model_id,
            backend_type="nli",
            probabilities=scores.probabilities,
            confidence=confidence,
            rationale=None,
            raw_output={"label": scores.label, "probabilities": scores.probabilities},
            latency_ms=latency_ms,
        )
