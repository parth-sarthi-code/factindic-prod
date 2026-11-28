"""Versioned SourceFact schema (v2.0.0) for FactIndic Architecture v4 Stage 3.

Compatibility note:
- Preserves `factindic.schemas.EvidenceSpan` and `factindic.schemas.CharSpan`
  conversion methods so existing retrieval/verification modules continue to work.
- Preserves `factindic.schemas.SourceFact` (v1) untouched in `schemas.py`; provides
  `migrate_v1_source_fact()` for explicit forward migration.
- Unknown fields remain `None` or `UNKNOWN` rather than being silently inferred.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

from factindic.schemas import (
    CharSpan,
    EvidenceSpan,
    LanguageCode,
    Modality,
    NumericValue,
    Polarity,
    ScriptType,
    SourceFact,
    TemporalExpression,
)

SOURCE_FACT_SCHEMA_VERSION = "2.0.0"


class ExtractionMethod(str, Enum):
    DETERMINISTIC = "deterministic"
    LLM = "llm"
    HYBRID = "hybrid"
    HUMAN = "human"
    UNKNOWN = "unknown"


class ValidationStatus(str, Enum):
    VALID = "valid"
    PARTIAL = "partial"
    INVALID = "invalid"
    UNVALIDATED = "unvalidated"


class InventoryCompletenessStatus(str, Enum):
    """Explicit machine-readable inventory completeness (never equate parseable with complete)."""

    COMPLETE = "complete"
    PARTIAL = "partial"
    FAILED = "failed"
    UNCERTAIN = "uncertain"


class SourceEvidenceSpan(BaseModel):
    """Exact character span in immutable source text, compatible with EvidenceSpan."""

    segment_id: str | None = None
    start_char: int
    end_char: int
    text: str
    normalized_text: str | None = None
    match_type: str = "source_extraction"

    def to_evidence_span(self, default_segment_id: str = "src") -> EvidenceSpan:
        """Convert to `factindic.schemas.EvidenceSpan` when bounds are non-negative."""
        return EvidenceSpan(
            segment_id=self.segment_id or default_segment_id,
            text=self.text,
            start_char=max(0, self.start_char),
            end_char=max(0, self.end_char),
            retrieval_score=1.0,
            match_type=self.match_type,
        )

    def to_char_span(self) -> CharSpan:
        """Convert to `factindic.schemas.CharSpan`."""
        return CharSpan(
            start_char=self.start_char,
            end_char=self.end_char,
            text=self.text,
        )

    @classmethod
    def from_evidence_span(cls, span: EvidenceSpan) -> SourceEvidenceSpan:
        return cls(
            segment_id=span.segment_id,
            start_char=span.start_char,
            end_char=span.end_char,
            text=span.text,
            match_type=span.match_type,
        )


class SourceFactV2(BaseModel):
    """Versioned evidence-linked source proposition (Architecture v4 Stage 3)."""

    schema_version: str = SOURCE_FACT_SCHEMA_VERSION
    fact_id: str

    # Core proposition structure (unknown remains None)
    subject: str | None = None
    predicate: str | None = None
    object: str | None = None
    qualifiers: list[str] = Field(default_factory=list)

    # Epistemic & attribution metadata
    polarity: Polarity = Polarity.UNKNOWN
    modality: Modality = Modality.UNKNOWN
    attribution: str | None = None

    # Structured values
    temporal: list[TemporalExpression] = Field(default_factory=list)
    quantities: list[NumericValue] = Field(default_factory=list)

    # Surface vs. normalized separation
    original_surface_forms: list[str] = Field(default_factory=list)
    normalized_representation: str | None = None

    # Multi-span source traceability
    evidence_spans: list[SourceEvidenceSpan] = Field(default_factory=list)
    source_sentence_ids: list[str] = Field(default_factory=list)

    # Provenance & validation
    extraction_method: ExtractionMethod = ExtractionMethod.UNKNOWN
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    validation_status: ValidationStatus = ValidationStatus.UNVALIDATED
    validation_errors: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class SourceFactInventory(BaseModel):
    """Collection of versioned source facts for a single source document."""

    schema_version: str = SOURCE_FACT_SCHEMA_VERSION
    document_id: str
    language: LanguageCode = LanguageCode.UNKNOWN
    scripts: list[ScriptType] = Field(default_factory=list)
    extraction_method: ExtractionMethod = ExtractionMethod.UNKNOWN
    facts: list[SourceFactV2] = Field(default_factory=list)
    completeness_status: InventoryCompletenessStatus = InventoryCompletenessStatus.UNCERTAIN
    completeness_reasons: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


def migrate_v1_source_fact(
    v1: SourceFact,
    *,
    extraction_method: ExtractionMethod = ExtractionMethod.UNKNOWN,
) -> SourceFactV2:
    """Explicitly migrate a legacy `schemas.SourceFact` (v1) to `SourceFactV2`."""
    spans = [
        SourceEvidenceSpan(
            start_char=s.start_char,
            end_char=s.end_char,
            text=s.text,
            match_type="migrated_v1",
        )
        for s in v1.evidence_spans
    ]
    return SourceFactV2(
        fact_id=v1.fact_id,
        subject=v1.subject,
        predicate=v1.predicate,
        object=v1.object,
        polarity=v1.polarity,
        modality=v1.modality,
        attribution=v1.attribution,
        temporal=list(v1.temporal_constraints),
        quantities=list(v1.numbers),
        original_surface_forms=[v1.proposition] if v1.proposition else [],
        normalized_representation=v1.proposition or None,
        evidence_spans=spans,
        extraction_method=extraction_method,
        confidence=v1.importance,
        validation_status=ValidationStatus.UNVALIDATED,
        metadata={"migrated_from_v1_status": v1.status, "entities": list(v1.entities)},
    )
