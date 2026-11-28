"""Shared typed schemas for the FactIndic pipeline.

Every stage exchanges structured Pydantic records rather than unstructured
strings, preserving original character offsets and provenance throughout.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, model_validator


class ScriptType(str, Enum):
    DEVANAGARI = "Devanagari"
    LATIN = "Latin"
    MIXED = "Mixed"
    OTHER = "Other"


class LanguageCode(str, Enum):
    HINDI = "hi"
    ENGLISH = "en"
    HI_EN = "hi-en"
    AMBIGUOUS = "ambiguous"
    UNKNOWN = "unknown"


class Polarity(str, Enum):
    POSITIVE = "positive"
    NEGATIVE = "negative"
    UNKNOWN = "unknown"


class Modality(str, Enum):
    CERTAIN = "certain"
    POSSIBLE = "possible"
    EXPECTED = "expected"
    REPORTED = "reported"
    CONDITIONAL = "conditional"
    UNKNOWN = "unknown"


class DecisionState(str, Enum):
    SUPPORTED = "supported"
    CONTRADICTED = "contradicted"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    UNCERTAIN = "uncertain"
    OMITTED_IMPORTANT_FACT = "omitted_important_fact"


class CharSpan(BaseModel):
    """Exact character span referencing an original text string."""

    start_char: int = Field(ge=0)
    end_char: int = Field(ge=0)
    text: str

    @model_validator(mode="after")
    def _validate_bounds(self) -> CharSpan:
        if self.end_char < self.start_char:
            raise ValueError(
                f"end_char ({self.end_char}) must be >= start_char ({self.start_char})"
            )
        return self


class TextSegment(BaseModel):
    """A paragraph, sentence, or clause segment with preserved offsets."""

    segment_id: str
    text: str
    normalized_text: str | None = None
    start_char: int = Field(ge=0)
    end_char: int = Field(ge=0)
    language: LanguageCode = LanguageCode.UNKNOWN
    scripts: list[ScriptType] = Field(default_factory=list)
    segment_type: str = "sentence"
    parent_segment_id: str | None = None


class Document(BaseModel):
    """Input source article with immutable original text and metadata."""

    document_id: str
    text: str
    title: str | None = None
    reference_date: str | None = None
    language: LanguageCode = LanguageCode.UNKNOWN
    scripts: list[ScriptType] = Field(default_factory=list)
    source_dataset: str | None = None
    split: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    segments: list[TextSegment] = Field(default_factory=list)


class Entity(BaseModel):
    """Canonical entity with surface forms and exact mention spans."""

    entity_id: str
    canonical_name: str
    surface_forms: list[str] = Field(default_factory=list)
    entity_type: str
    source_spans: list[CharSpan] = Field(default_factory=list)
    aliases: list[str] = Field(default_factory=list)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class NumericValue(BaseModel):
    """Structured numeric/currency/percentage value preserving original surface."""

    value: float
    scale: str | None = None
    unit: str | None = None
    normalized_value: float
    surface_form: str
    qualifier: str | None = None  # e.g., "at_least", "at_most", "approx", "exact"
    source_span: tuple[int, int]


class TemporalExpression(BaseModel):
    """Structured temporal expression preserving ambiguity and reference date."""

    surface_form: str
    normalized_time: str | None = None
    time_type: str  # absolute, relative, duration, frequency, ordering, deadline, uncertain
    reference_date: str | None = None
    resolved_value: str | None = None
    resolution_status: str = "unresolved"  # resolved, unresolved, ambiguous
    certainty: Modality = Modality.CERTAIN
    source_span: tuple[int, int]


class Event(BaseModel):
    """Event-time structure linking an action to its temporal anchor."""

    event_id: str
    event: str
    time_expression: str | None = None
    time_relation: str | None = None
    certainty: Modality = Modality.CERTAIN
    source_span: tuple[int, int] | None = None


class SourceFact(BaseModel):
    """Atomic proposition extracted from the source document."""

    fact_id: str
    proposition: str
    subject: str | None = None
    predicate: str | None = None
    object: str | None = None
    fact_type: str = "general"
    importance: float = Field(default=0.5, ge=0.0, le=1.0)
    evidence_spans: list[CharSpan] = Field(default_factory=list)
    entities: list[str] = Field(default_factory=list)
    numbers: list[NumericValue] = Field(default_factory=list)
    temporal_constraints: list[TemporalExpression] = Field(default_factory=list)
    polarity: Polarity = Polarity.POSITIVE
    modality: Modality = Modality.CERTAIN
    attribution: str | None = None
    status: str = "source_supported"


class Summary(BaseModel):
    """Generated summary with provenance and generation metadata."""

    document_id: str
    text: str
    mode: str = "baseline"  # baseline | fact_aware | revised
    model_id: str | None = None
    provider: str | None = None
    prompt_version: str | None = None
    latency_ms: float | None = None
    cached: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class SummaryClaim(BaseModel):
    """Atomic proposition decomposed from a generated summary."""

    claim_id: str
    text: str
    source_sentence_id: str | None = None
    start_char: int = Field(ge=0)
    end_char: int = Field(ge=0)
    subject: str | None = None
    predicate: str | None = None
    object: str | None = None
    time: str | None = None
    polarity: Polarity = Polarity.POSITIVE
    modality: Modality = Modality.CERTAIN
    attribution: str | None = None
    claim_type: str = "event"
    language: LanguageCode = LanguageCode.UNKNOWN
    numbers: list[NumericValue] = Field(default_factory=list)
    temporal_expressions: list[TemporalExpression] = Field(default_factory=list)


class EvidenceSpan(BaseModel):
    """Retrieved source segment supporting or contradicting a summary claim."""

    segment_id: str
    text: str
    start_char: int = Field(ge=0)
    end_char: int = Field(ge=0)
    retrieval_score: float = 0.0
    match_type: str = "lexical"  # exact_numeric, exact_entity, lexical, semantic


class EvidenceBundle(BaseModel):
    """Collection of source evidence spans aligned to a summary claim."""

    claim_id: str
    evidence: list[EvidenceSpan] = Field(default_factory=list)
    evidence_type: str = "insufficient"  # direct, multi_sentence, coreference, insufficient


class NLIScores(BaseModel):
    """Calibrated NLI prediction record."""

    label: str  # entailment | neutral | contradiction
    probabilities: dict[str, float] = Field(default_factory=dict)
    model_id: str | None = None


class VerificationResult(BaseModel):
    """Layered verification decision for a single summary claim."""

    claim_id: str
    nli: NLIScores | None = None
    verifier_backend: str | None = None
    verifier_model_id: str | None = None
    verifier_confidence: float | None = None
    verifier_rationale: str | None = None
    verifier_raw_output: dict[str, Any] = Field(default_factory=dict)
    verifier_latency_ms: float | None = None
    entity_check: str = "not_applicable"  # pass | conflict | not_applicable
    numeric_check: str = "not_applicable"  # pass | conflict | unsupported | not_applicable
    temporal_check: str = "not_applicable"  # pass | conflict | unsupported | ambiguous | not_applicable
    relation_check: str = "not_applicable"
    evidence_quality: str = "insufficient"  # direct | multi_sentence | insufficient
    decision: DecisionState
    reasons: list[str] = Field(default_factory=list)
    evidence_bundle: EvidenceBundle | None = None


class RevisionResult(BaseModel):
    """Output of conservative, evidence-constrained summary revision."""

    document_id: str
    original_summary: str
    revised_summary: str
    actions_taken: list[str] = Field(default_factory=list)
    reverified_results: list[VerificationResult] = Field(default_factory=list)


class PipelineAuditReport(BaseModel):
    """End-to-end audit report for a single document."""

    document_id: str
    language: LanguageCode
    scripts: list[ScriptType]
    summary: Summary
    claims: list[SummaryClaim] = Field(default_factory=list)
    verification_results: list[VerificationResult] = Field(default_factory=list)
    omitted_facts: list[SourceFact] = Field(default_factory=list)
    revision: RevisionResult | None = None
    decision_counts: dict[str, int] = Field(default_factory=dict)
    latency_ms: float | None = None
    warnings: list[str] = Field(default_factory=list)
