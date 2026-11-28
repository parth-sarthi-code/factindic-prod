"""Typed API request/response contracts reusing FactIndic v4 schemas directly."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from factindic.v4.schemas import FactIndicV4Result

PipelineMode = Literal["transformer_arch", "deterministic", "lfm3_p1", "lfm3_comprehensive"]
InputLanguageHint = Literal["auto", "hi", "en", "hi_en_deva", "hi_en_roman"]
OutputLanguageOption = Literal["same", "hi", "en", "hi_en_deva", "hi_en_roman"]
SummaryLengthOption = Literal["short", "concise", "detailed"]


class SummarizeRequest(BaseModel):
    """Input payload for POST /api/summarize."""

    source_text: str = Field(..., min_length=1, max_length=250_000)
    document_id: str | None = None
    input_language: InputLanguageHint = "auto"
    output_language: OutputLanguageOption = "same"
    mode: PipelineMode = "transformer_arch"
    summary_length: SummaryLengthOption = "concise"
    max_words: int | None = Field(default=None, ge=15, le=400)
    fact_budget: int = Field(default=4, ge=1, le=10)
    max_revisions: int = Field(default=2, ge=0, le=4)
    use_nli: bool = True
    use_llm_summary: bool = True
    save_artifacts: bool = False


class SummarizeResponse(BaseModel):
    """Serialized FactIndicV4Result envelope plus immutable source text and telemetry."""

    source_text: str
    mode: PipelineMode
    result: FactIndicV4Result
    telemetry: dict[str, Any] = Field(default_factory=dict)


class ExampleItem(BaseModel):
    """Sample document from the repository's 4-language development benchmark."""

    document_id: str
    category: str
    label: str
    source_text: str


class HealthResponse(BaseModel):
    """Runtime & GPU health summary."""

    status: str = "ok"
    model_loaded: bool = False
    nli_loaded: bool = False
    model_id: str | None = None
    resolved_revision: str | None = None
    cuda_available: bool = False
    vram_allocated_mb: float = 0.0
    vram_total_mb: float = 0.0
    active_mode: str | None = None
