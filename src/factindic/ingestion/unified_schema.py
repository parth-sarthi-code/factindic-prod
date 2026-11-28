"""Unified dataset schema across Categories A, B, C, and D."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from factindic.language.fine_classifier import FineScriptClass
from factindic.schemas import LanguageCode

DatasetCategory = Literal[
    "supervised_summarization",
    "natural_code_mixed",
    "controlled_synthetic",
    "factuality_evaluation",
]


class UnifiedRecord(BaseModel):
    """Unified, provenance-preserving record for the reworked FactIndic dataset."""

    example_id: str
    source_article_id: str
    source_dataset: str
    source_split: str
    category: DatasetCategory
    language: LanguageCode
    script: FineScriptClass
    is_code_mixed: bool = False
    text_type: str
    granularity: Literal[
        "document", "sentence", "aligned_sentence_triple", "generated_summary"
    ] = "document"
    source_text: str
    normalized_text: str | None = None
    reference_summary: str | None = None
    headline: str | None = None
    summary_type: Literal["human", "model_generated"] | None = None
    annotations: dict[str, list[Any]] = Field(
        default_factory=lambda: {"entities": [], "numbers": [], "dates": [], "claims": []}
    )
    annotation_quality: Literal[
        "unannotated", "weak_automated", "model_generated", "human_reviewed", "gold"
    ] = "unannotated"
    annotation_provenance: list[str] = Field(default_factory=list)
    license: str
    original_record_id: str
    metadata: dict[str, Any] = Field(default_factory=dict)
