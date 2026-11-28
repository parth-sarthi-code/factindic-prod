"""Versioned Source Fact Inventory (FactIndic Architecture v4, Stage 3)."""

from factindic.fact_inventory.base import SourceFactExtractor
from factindic.fact_inventory.comprehensive_extractor import (
    ComprehensiveLLMFactExtractor,
    DocumentUnderstanding,
    ExtractionBudgetConfig,
    InventoryReconciliationReport,
    reconcile_inventory_coverage,
)
from factindic.fact_inventory.deterministic_extractor import DeterministicFactExtractor
from factindic.fact_inventory.llm_extractor import (
    JSONCompletionBackend,
    StructuredLLMFactExtractor,
)
from factindic.fact_inventory.schema import (
    SOURCE_FACT_SCHEMA_VERSION,
    ExtractionMethod,
    InventoryCompletenessStatus,
    SourceEvidenceSpan,
    SourceFactInventory,
    SourceFactV2,
    ValidationStatus,
    migrate_v1_source_fact,
)
from factindic.fact_inventory.validator import (
    EvidenceSpanValidationResult,
    FactValidationResult,
    InventoryValidationReport,
    validate_evidence_span,
    validate_fact_evidence,
    validate_inventory_evidence,
)

__all__ = [
    "SOURCE_FACT_SCHEMA_VERSION",
    "ExtractionMethod",
    "InventoryCompletenessStatus",
    "SourceEvidenceSpan",
    "SourceFactInventory",
    "SourceFactV2",
    "ValidationStatus",
    "migrate_v1_source_fact",
    "EvidenceSpanValidationResult",
    "FactValidationResult",
    "InventoryValidationReport",
    "validate_evidence_span",
    "validate_fact_evidence",
    "validate_inventory_evidence",
    "SourceFactExtractor",
    "ComprehensiveLLMFactExtractor",
    "DocumentUnderstanding",
    "ExtractionBudgetConfig",
    "InventoryReconciliationReport",
    "reconcile_inventory_coverage",
    "DeterministicFactExtractor",
    "JSONCompletionBackend",
    "StructuredLLMFactExtractor",
]
