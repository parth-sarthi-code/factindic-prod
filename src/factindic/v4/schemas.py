"""Typed contracts for the end-to-end FactIndic v4 pipeline (Stages A-H)."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

from factindic.fact_inventory.schema import (
    InventoryCompletenessStatus,
    SourceFactInventory,
    SourceFactV2,
)
from factindic.schemas import Document, LanguageCode, Modality, Polarity, ScriptType


class V4ClaimStatus(str, Enum):
    SUPPORTED = "supported"
    PARTIALLY_SUPPORTED = "partially_supported"
    UNSUPPORTED = "unsupported"
    CONTRADICTED = "contradicted"
    UNCERTAIN = "uncertain"


class ClauseType(str, Enum):
    MAIN = "main"
    RELATIVE = "relative"
    CONDITIONAL = "conditional"
    CAUSAL = "causal"
    CONCESSIVE = "concessive"
    TEMPORAL = "temporal"
    ATTRIBUTIVE = "attributive"
    PURPOSE = "purpose"
    COORDINATED = "coordinated"
    QUALIFICATION = "qualification"
    CONTRAST = "contrast"
    UNCERTAIN = "uncertain"


class ClauseUnit(BaseModel):
    """Structured semantic clause anchored to immutable source offsets."""

    clause_id: str
    source_sentence_id: str
    parent_clause_id: str | None = None
    source_start: int = Field(ge=0)
    source_end: int = Field(ge=0)
    exact_surface_text: str
    clause_type: ClauseType = ClauseType.MAIN
    grammatical_role: str = "primary_proposition"
    subject: str | None = None
    predicate: str | None = None
    object: str | None = None
    attribution: str | None = None
    polarity: Polarity = Polarity.UNKNOWN
    modality: Modality = Modality.UNKNOWN
    temporal_scope: str | None = None
    conditional_scope: str | None = None
    causal_parent: str | None = None
    contrast_parent: str | None = None
    qualification_parent: str | None = None
    importance_signals: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.7, ge=0.0, le=1.0)
    extraction_status: str = "extracted"  # extracted | ambiguous_kept_whole | no_split


class RelationType(str, Enum):
    QUALIFIES = "qualifies"
    SUPPORTS = "supports"
    EXPLAINS = "explains"
    CAUSES = "causes"
    CONTRASTS = "contrasts"
    ATTRIBUTES = "attributes"
    TEMPORALLY_BOUNDS = "temporally_bounds"
    CONDITIONALLY_BOUNDS = "conditionally_bounds"
    AFFECTS = "affects"
    ELABORATES = "elaborates"


class FactRelation(BaseModel):
    """Directed dependency/semantic relation between two extracted facts."""

    relation_id: str
    source_fact_id: str
    target_fact_id: str
    relationship_type: RelationType
    source_evidence: str
    evidence_span: tuple[int, int] | None = None
    confidence: float = Field(default=0.75, ge=0.0, le=1.0)
    origin: str = "clause_structure"


class IngestedDocument(BaseModel):
    """Stage A output: immutable source document with hash and segments."""

    document: Document
    source_hash: str
    language: LanguageCode
    language_confidence: float = 0.0
    language_evidence: dict[str, Any] = Field(default_factory=dict)
    scripts: list[ScriptType] = Field(default_factory=list)


class NormalizedFactInventory(BaseModel):
    """Stage C output: conservatively normalized/deduplicated inventory preserving conflicts."""

    document_id: str
    facts: list[SourceFactV2] = Field(default_factory=list)
    merged_duplicate_groups: list[list[str]] = Field(default_factory=list)
    conflict_pairs: list[tuple[str, str]] = Field(default_factory=list)
    original_fact_count: int = 0
    deduplicated_fact_count: int = 0
    completeness_status: InventoryCompletenessStatus = InventoryCompletenessStatus.UNCERTAIN
    completeness_reasons: list[str] = Field(default_factory=list)


class RankedFact(BaseModel):
    """Stage D ranked source fact entry."""

    fact: SourceFactV2
    salience_score: float
    must_not_omit: bool = False
    priority_tier: str = "optional"  # critical | high | optional
    topic_relevance_score: float = 0.0
    reasons: list[str] = Field(default_factory=list)
    selected: bool = False


class CoveragePlan(BaseModel):
    """Stage D output: salience-ranked blueprint tracking selected & unselected facts."""

    document_id: str
    fact_budget: int
    selected_facts: list[RankedFact] = Field(default_factory=list)
    unselected_facts: list[RankedFact] = Field(default_factory=list)
    critical_facts: list[RankedFact] = Field(default_factory=list)
    optional_facts: list[RankedFact] = Field(default_factory=list)
    omitted_facts: list[RankedFact] = Field(default_factory=list)
    must_include_fact_ids: list[str] = Field(default_factory=list)
    critical_fact_ids: list[str] = Field(default_factory=list)
    high_priority_fact_ids: list[str] = Field(default_factory=list)
    optional_fact_ids: list[str] = Field(default_factory=list)
    selected_fact_ids: list[str] = Field(default_factory=list)
    omitted_fact_ids: list[str] = Field(default_factory=list)
    selected_clause_ids: list[str] = Field(default_factory=list)
    required_qualification_ids: list[str] = Field(default_factory=list)
    dependency_relations: list[FactRelation] = Field(default_factory=list)
    expected_coverage_ratio: float = 0.0
    compression_target: str = "concise"
    compression_budget: int = 90
    estimated_word_count: int = 0
    coverage_risks: list[str] = Field(default_factory=list)
    omission_reasons: dict[str, str] = Field(default_factory=dict)


class GeneratedDraftSummary(BaseModel):
    """Stage E output: summary generated strictly from the Stage D coverage plan."""

    document_id: str
    text: str
    target_language: LanguageCode
    target_scripts: list[ScriptType] = Field(default_factory=list)
    used_fact_ids: list[str] = Field(default_factory=list)
    expressed_fact_ids: list[str] = Field(default_factory=list)
    omitted_fact_ids: list[str] = Field(default_factory=list)
    compression_target: str = "concise"
    generator_name: str
    prompt_sha256: str | None = None
    model_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ClaimVerificationRecord(BaseModel):
    """Stage F per-proposition verification record against SourceFactInventory & source."""

    claim_id: str
    claim_text: str
    start_char: int = 0
    end_char: int = 0
    status: V4ClaimStatus
    matched_fact_ids: list[str] = Field(default_factory=list)
    supporting_evidence_texts: list[str] = Field(default_factory=list)
    entity_consistent: bool | None = None
    spo_consistent: bool | None = None
    polarity_consistent: bool | None = None
    modality_consistent: bool | None = None
    numeric_status: str = "not_applicable"
    temporal_status: str = "not_applicable"
    unit_consistent: bool | None = None
    causal_consistent: bool | None = None
    attribution_consistent: bool | None = None
    trace_links: list[dict[str, Any]] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)


class VerificationSummaryReport(BaseModel):
    """Stage F aggregate verification report for a summary draft or final summary."""

    document_id: str
    summary_text: str
    claim_results: list[ClaimVerificationRecord] = Field(default_factory=list)
    status_counts: dict[str, int] = Field(default_factory=dict)


class CoverageReport(BaseModel):
    """Stage G output: source coverage check independent of claim consistency."""

    document_id: str
    critical_fact_coverage: float = 0.0
    selected_fact_coverage: float = 0.0
    quantitative_preservation_rate: float = 1.0
    attribution_preservation_rate: float = 1.0
    source_completeness_ratio: float = 0.0
    covered_fact_ids: list[str] = Field(default_factory=list)
    important_omissions: list[str] = Field(default_factory=list)
    potential_over_compression: bool = False


class RevisionStep(BaseModel):
    """Single bounded Stage H revision iteration."""

    attempt: int
    before_text: str
    after_text: str
    actions: list[str] = Field(default_factory=list)
    reverified_status_counts: dict[str, int] = Field(default_factory=dict)


class RevisionOutcome(BaseModel):
    """Stage H output: conservatively revised summary + full reverified trace."""

    document_id: str
    original_text: str
    final_text: str
    revision_count: int = 0
    steps: list[RevisionStep] = Field(default_factory=list)
    final_verification: VerificationSummaryReport
    exhausted_budget: bool = False


class FactIndicV4Result(BaseModel):
    """Complete end-to-end FactIndic v4 package (Stages A-H)."""

    run_id: str = ""
    document_id: str
    source_hash: str
    language: LanguageCode
    scripts: list[ScriptType] = Field(default_factory=list)
    raw_inventory: SourceFactInventory
    normalized_inventory: NormalizedFactInventory
    clauses: list[ClauseUnit] = Field(default_factory=list)
    fact_relations: list[FactRelation] = Field(default_factory=list)
    coverage_plan: CoveragePlan
    draft_summary: GeneratedDraftSummary
    initial_verification: VerificationSummaryReport
    initial_coverage: CoverageReport
    revision_outcome: RevisionOutcome
    final_coverage: CoverageReport
    stage_statuses: dict[str, str] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    failures: list[str] = Field(default_factory=list)
    config_metadata: dict[str, Any] = Field(default_factory=dict)
    latency_ms: float = 0.0
