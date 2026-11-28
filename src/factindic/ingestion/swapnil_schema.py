"""Normalized schemas for integrating Swapnil-Pramanik/FactIndic upstream data."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from factindic.schemas import LanguageCode, ScriptType


class WeakChecklist(BaseModel):
    """Weak automated fact checklist (NOT complete gold-standard claims)."""

    entities: list[str] = Field(default_factory=list)
    numbers: list[str] = Field(default_factory=list)
    dates: list[str] = Field(default_factory=list)
    protected_spans: list[list[int]] = Field(default_factory=list)
    annotation_quality: Literal["weak_automated"] = "weak_automated"


class UpstreamArticleRecord(BaseModel):
    """Normalized original Hindi XL-Sum article with provenance."""

    example_id: str
    source_article_id: str
    source_dataset: str = "Swapnil-Pramanik/FactIndic"
    upstream_source_dataset: str = "csebuetnlp/xlsum"
    upstream_split: str = "test"
    split: str = "upstream_test_holdout"
    title: str | None = None
    text: str
    reference_summary: str | None = None
    n_words: int | None = None
    language: LanguageCode
    scripts: list[ScriptType]
    weak_checklist: WeakChecklist
    checklist_audit: dict[str, Any] | None = None


class CodeMixedVariantRecord(BaseModel):
    """Code-mixed variant linked to its parent source_article_id."""

    example_id: str
    source_article_id: str
    variant_type: Literal["random_level", "stretch"]
    mixing_level: str
    split: str = "upstream_test_holdout"
    text: str
    language: LanguageCode
    scripts: list[ScriptType]
    n_eligible: int | None = None
    n_replaced: int = 0
    replaced: list[str] = Field(default_factory=list)
    fact_english: dict[str, str] = Field(default_factory=dict)
    synthetic_code_mixed: bool = True


class GeneratedSummaryRecord(BaseModel):
    """Model-generated summary linked to source article, variant, scores, and hand tags."""

    example_id: str
    source_article_id: str
    variant_id: str
    split: str = "upstream_test_holdout"
    variant_type: Literal["random_level", "stretch"]
    mixing_level: str
    prompt: str
    model_id: str
    setup: str | None = None
    summary_text: str
    n_input_tokens: int | None = None
    n_output_tokens: int | None = None
    hit_max_tokens: bool | None = None
    time_s: float | None = None
    is_ground_truth: Literal[False] = False
    auto_scores: dict[str, Any] = Field(default_factory=dict)
    human_error_tags: dict[str, Any] | None = None
