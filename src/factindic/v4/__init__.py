"""End-to-end FactIndic Architecture v4 pipeline (Stages A-H)."""

from factindic.v4.clause_segmenter import reconstruct_clause_facts, segment_document_clauses
from factindic.v4.coverage import verify_coverage
from factindic.v4.generator import (
    GroundedPlanSummarizer,
    LFM3PlanSummaryBackend,
    SummaryTextBackend,
    detect_and_clean_repetition,
)
from factindic.v4.ingestion import ingest_source
from factindic.v4.inventory import extract_source_inventory
from factindic.v4.normalizer import normalize_and_deduplicate
from factindic.v4.pipeline import FactIndicV4Pipeline, write_run_artifacts
from factindic.v4.planner import build_coverage_plan
from factindic.v4.relations import build_fact_relations
from factindic.v4.reviser import revise_summary_conservatively
from factindic.v4.schemas import (
    ClaimVerificationRecord,
    ClauseType,
    ClauseUnit,
    CoveragePlan,
    CoverageReport,
    FactIndicV4Result,
    FactRelation,
    GeneratedDraftSummary,
    IngestedDocument,
    NormalizedFactInventory,
    RankedFact,
    RelationType,
    RevisionOutcome,
    RevisionStep,
    V4ClaimStatus,
    VerificationSummaryReport,
)
from factindic.v4.verifier import FactIndicV4Verifier

__all__ = [
    "FactIndicV4Pipeline",
    "write_run_artifacts",
    "segment_document_clauses",
    "reconstruct_clause_facts",
    "build_fact_relations",
    "detect_and_clean_repetition",
    "ingest_source",
    "extract_source_inventory",
    "normalize_and_deduplicate",
    "build_coverage_plan",
    "GroundedPlanSummarizer",
    "LFM3PlanSummaryBackend",
    "SummaryTextBackend",
    "FactIndicV4Verifier",
    "verify_coverage",
    "revise_summary_conservatively",
    "V4ClaimStatus",
    "ClauseType",
    "ClauseUnit",
    "RelationType",
    "FactRelation",
    "IngestedDocument",
    "NormalizedFactInventory",
    "RankedFact",
    "CoveragePlan",
    "GeneratedDraftSummary",
    "ClaimVerificationRecord",
    "VerificationSummaryReport",
    "CoverageReport",
    "RevisionStep",
    "RevisionOutcome",
    "FactIndicV4Result",
]
