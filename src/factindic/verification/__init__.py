"""Verification modules: NLI, deterministic numeric/temporal checks, and decision engine."""

from factindic.verification.d1_verifier import LiquidD1Verifier
from factindic.verification.decision_engine import DecisionConfig, DecisionEngine
from factindic.verification.nli import NLIPredictor, TransformersNLI
from factindic.verification.numeric_check import check_numeric_consistency
from factindic.verification.temporal_check import check_temporal_consistency
from factindic.verification.verifier_base import ClaimVerifier, VerifierOutput

__all__ = [
    "ClaimVerifier",
    "DecisionConfig",
    "DecisionEngine",
    "LiquidD1Verifier",
    "NLIPredictor",
    "TransformersNLI",
    "VerifierOutput",
    "check_numeric_consistency",
    "check_temporal_consistency",
]
