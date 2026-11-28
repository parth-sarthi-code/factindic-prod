"""Independent evidence-span validation against immutable source text.

Requirements enforced:
- Validates exact [start_char, end_char) against immutable `source_text`.
- Supports Unicode, Devanagari, Roman Hinglish, and mixed-script text.
- Supports multiple evidence spans per fact.
- Detects negative, inverted, out-of-bounds, empty, and text-mismatched spans.
- Distinguishes `source_text` from `normalized_text` (never accepts normalized-only
  matches as valid source offsets).
- Never silently repairs invalid offsets.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from factindic.fact_inventory.schema import (
    SourceEvidenceSpan,
    SourceFactInventory,
    SourceFactV2,
    ValidationStatus,
)
from factindic.language.normalization import normalize_text


class EvidenceSpanValidationResult(BaseModel):
    span_index: int
    valid: bool
    error: str | None = None
    actual_slice: str | None = None
    matches_normalized_only: bool = False


class FactValidationResult(BaseModel):
    fact_id: str
    status: ValidationStatus
    valid_span_count: int
    total_span_count: int
    span_results: list[EvidenceSpanValidationResult] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class InventoryValidationReport(BaseModel):
    document_id: str
    total_facts: int
    valid_facts: int
    partial_facts: int
    invalid_facts: int
    total_spans: int
    valid_spans: int
    invalid_spans: int
    fact_results: list[FactValidationResult] = Field(default_factory=list)


def validate_evidence_span(
    source_text: str,
    span: SourceEvidenceSpan,
    *,
    span_index: int = 0,
) -> EvidenceSpanValidationResult:
    """Validate a single `SourceEvidenceSpan` against immutable `source_text`."""
    n = len(source_text)
    if span.start_char < 0 or span.end_char < 0:
        return EvidenceSpanValidationResult(
            span_index=span_index,
            valid=False,
            error=f"negative_offset:[{span.start_char},{span.end_char})",
        )
    if span.end_char < span.start_char:
        return EvidenceSpanValidationResult(
            span_index=span_index,
            valid=False,
            error=f"inverted_offset:[{span.start_char},{span.end_char})",
        )
    if span.end_char > n:
        return EvidenceSpanValidationResult(
            span_index=span_index,
            valid=False,
            error=f"out_of_bounds:[{span.start_char},{span.end_char})_len={n}",
        )
    if span.start_char == span.end_char or not span.text:
        return EvidenceSpanValidationResult(
            span_index=span_index,
            valid=False,
            error="empty_span",
        )

    actual = source_text[span.start_char : span.end_char]
    if actual == span.text:
        return EvidenceSpanValidationResult(
            span_index=span_index,
            valid=True,
            actual_slice=actual,
        )

    # Distinguish immutable source text from normalized text: still INVALID!
    norm_only = normalize_text(actual) == normalize_text(span.text)
    return EvidenceSpanValidationResult(
        span_index=span_index,
        valid=False,
        error="normalized_only_mismatch" if norm_only else "source_text_mismatch",
        actual_slice=actual,
        matches_normalized_only=norm_only,
    )


def validate_fact_evidence(
    source_text: str,
    fact: SourceFactV2,
    *,
    update_fact: bool = False,
) -> FactValidationResult:
    """Validate all evidence spans for a single `SourceFactV2`."""
    if not fact.evidence_spans:
        result = FactValidationResult(
            fact_id=fact.fact_id,
            status=ValidationStatus.INVALID,
            valid_span_count=0,
            total_span_count=0,
            errors=["missing_evidence_spans"],
        )
        if update_fact:
            fact.validation_status = ValidationStatus.INVALID
            fact.validation_errors = list(result.errors)
        return result

    span_results = [
        validate_evidence_span(source_text, sp, span_index=idx)
        for idx, sp in enumerate(fact.evidence_spans)
    ]
    valid_count = sum(1 for r in span_results if r.valid)
    errors = [f"span_{r.span_index}:{r.error}" for r in span_results if not r.valid and r.error]

    if valid_count == len(span_results):
        status = ValidationStatus.VALID
    elif valid_count > 0:
        status = ValidationStatus.PARTIAL
    else:
        status = ValidationStatus.INVALID

    if update_fact:
        fact.validation_status = status
        fact.validation_errors = list(errors)

    return FactValidationResult(
        fact_id=fact.fact_id,
        status=status,
        valid_span_count=valid_count,
        total_span_count=len(span_results),
        span_results=span_results,
        errors=errors,
    )


def validate_inventory_evidence(
    source_text: str,
    inventory: SourceFactInventory,
    *,
    update_facts: bool = False,
) -> InventoryValidationReport:
    """Validate every fact and span in a `SourceFactInventory`."""
    fact_results = [
        validate_fact_evidence(source_text, fact, update_fact=update_facts)
        for fact in inventory.facts
    ]
    valid_facts = sum(1 for r in fact_results if r.status == ValidationStatus.VALID)
    partial_facts = sum(1 for r in fact_results if r.status == ValidationStatus.PARTIAL)
    invalid_facts = sum(1 for r in fact_results if r.status == ValidationStatus.INVALID)
    total_spans = sum(r.total_span_count for r in fact_results)
    valid_spans = sum(r.valid_span_count for r in fact_results)
    invalid_spans = total_spans - valid_spans

    return InventoryValidationReport(
        document_id=inventory.document_id,
        total_facts=len(inventory.facts),
        valid_facts=valid_facts,
        partial_facts=partial_facts,
        invalid_facts=invalid_facts,
        total_spans=total_spans,
        valid_spans=valid_spans,
        invalid_spans=invalid_spans,
        fact_results=fact_results,
    )
