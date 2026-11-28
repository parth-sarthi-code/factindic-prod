"""Model-agnostic LLM extraction interface with strict Pydantic & offset validation.

Does not hardcode or select a winning LLM; any backend implementing
`JSONCompletionBackend` (local HF model, Groq, OpenAI-compatible, or mock)
can be plugged in and evaluated against the common `SourceFactInventory` schema.
"""

from __future__ import annotations

import json
import re
from typing import Any, Protocol

from pydantic import BaseModel, Field

from factindic.fact_inventory.schema import (
    ExtractionMethod,
    SourceEvidenceSpan,
    SourceFactInventory,
    SourceFactV2,
    ValidationStatus,
)
from factindic.fact_inventory.validator import validate_inventory_evidence
from factindic.ingestion.offsets import find_exact_span
from factindic.language.language_id import detect_language
from factindic.language.normalization import normalize_text
from factindic.language.script_id import detect_scripts
from factindic.schemas import Document, Modality, NumericValue, Polarity, TemporalExpression

LLM_EXTRACTION_SYSTEM_PROMPT = """You are a precise multilingual (Hindi, English, Hinglish) source fact extractor.
Extract atomic factual propositions from the provided source article as strict JSON.

Rules:
1. Never invent or guess missing fields. Leave unknown fields as null.
2. Every fact MUST include `evidence_quotes` as a JSON array of 1 or more exact verbatim substrings copied from the source article.
3. Preserve `polarity` ("positive" | "negative" | "unknown"), `modality` ("certain" | "possible" | "expected" | "reported" | "conditional" | "unknown"), and `attribution` (speaker/source or null).
4. Extract `temporal_surface_forms` (list of strings) and `quantity_surface_forms` (list of {"surface_form": str, "value": number, "unit": str|null}) when present.
5. Output ONLY valid JSON matching this exact schema (no markdown, no extra commentary):
{"facts": [{"subject": str|null, "predicate": str|null, "object": str|null, "qualifiers": [str], "polarity": "positive"|"negative"|"unknown", "modality": "certain"|"possible"|"expected"|"reported"|"conditional"|"unknown", "attribution": str|null, "temporal_surface_forms": [str], "quantity_surface_forms": [{"surface_form": str, "value": number, "unit": str|null}], "evidence_quotes": [str]}]}"""


class JSONCompletionBackend(Protocol):
    """Minimal pluggable backend interface for structured LLM extraction."""

    model_id: str

    def generate_json(self, system_prompt: str, user_prompt: str) -> str:
        """Return a raw JSON string response."""
        ...


class RawLLMSpan(BaseModel):
    start_char: int | None = None
    end_char: int | None = None
    text: str
    segment_id: str | None = None


class RawLLMFact(BaseModel):
    subject: str | None = None
    predicate: str | None = None
    object: str | None = None
    qualifiers: list[str] = Field(default_factory=list)
    polarity: str = "unknown"
    modality: str = "unknown"
    attribution: str | None = None
    temporal_surface_forms: list[str] = Field(default_factory=list)
    quantity_surface_forms: list[dict[str, Any]] = Field(default_factory=list)
    evidence_quotes: list[str] = Field(default_factory=list)
    evidence_spans: list[RawLLMSpan] = Field(default_factory=list)
    source_sentence_ids: list[str] = Field(default_factory=list)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class RawLLMInventoryPayload(BaseModel):
    facts: list[RawLLMFact] = Field(default_factory=list)


def _strip_json_fences(raw: str) -> str:
    cleaned = raw.strip()
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else cleaned


def _parse_polarity(val: str | None) -> Polarity:
    if not val:
        return Polarity.UNKNOWN
    low = val.strip().lower()
    for p in Polarity:
        if p.value == low:
            return p
    return Polarity.UNKNOWN


def _parse_modality(val: str | None) -> Modality:
    if not val:
        return Modality.UNKNOWN
    low = val.strip().lower()
    for m in Modality:
        if m.value == low:
            return m
    return Modality.UNKNOWN


class StructuredLLMFactExtractor:
    """Structured LLM fact extractor with strict schema & offset validation."""

    def __init__(self, backend: JSONCompletionBackend, *, name: str | None = None) -> None:
        self.backend = backend
        self.name = name or f"llm:{backend.model_id}"

    def extract(self, document: Document, *, system_prompt: str | None = None) -> SourceFactInventory:
        user_prompt = (
            f"Document ID: {document.document_id}\n"
            f"Reference Date: {document.reference_date or 'unknown'}\n"
            f"Article Text:\n{document.text}"
        )
        raw_response = self.backend.generate_json(
            system_prompt or LLM_EXTRACTION_SYSTEM_PROMPT, user_prompt
        )
        payload = RawLLMInventoryPayload.model_validate(
            json.loads(_strip_json_fences(raw_response))
        )

        doc_lang = (
            document.language
            if document.language.value != "unknown"
            else detect_language(document.text)
        )
        doc_scripts = document.scripts or detect_scripts(document.text)

        facts: list[SourceFactV2] = []
        for idx, rf in enumerate(payload.facts, start=1):
            spans: list[SourceEvidenceSpan] = []

            # Preserve explicit offsets verbatim (never silently repair!)
            for sp in rf.evidence_spans:
                if sp.start_char is not None and sp.end_char is not None:
                    spans.append(
                        SourceEvidenceSpan(
                            segment_id=sp.segment_id,
                            start_char=sp.start_char,
                            end_char=sp.end_char,
                            text=sp.text,
                            normalized_text=normalize_text(sp.text),
                            match_type="llm_explicit_span",
                        )
                    )

            # Resolve verbatim quotes if explicit spans were not provided
            if not spans:
                for quote in rf.evidence_quotes:
                    found = find_exact_span(document.text, quote)
                    if found is not None:
                        spans.append(
                            SourceEvidenceSpan(
                                start_char=found.start_char,
                                end_char=found.end_char,
                                text=found.text,
                                normalized_text=normalize_text(found.text),
                                match_type="llm_verbatim_quote",
                            )
                        )
                    else:
                        # Record unanchored quote with invalid sentinel offset so validator flags it
                        spans.append(
                            SourceEvidenceSpan(
                                start_char=-1,
                                end_char=-1,
                                text=quote,
                                match_type="llm_unmatched_quote",
                            )
                        )

            temps = []
            for t_str in rf.temporal_surface_forms:
                t_span = find_exact_span(document.text, t_str)
                temps.append(
                    TemporalExpression(
                        surface_form=t_str,
                        normalized_time=t_str if t_span else None,
                        time_type="unknown",
                        reference_date=document.reference_date,
                        resolution_status="resolved" if t_span else "unresolved",
                        source_span=(t_span.start_char, t_span.end_char) if t_span else (0, 0),
                    )
                )

            quants = []
            for q_obj in rf.quantity_surface_forms:
                surf = str(q_obj.get("surface_form", ""))
                val = q_obj.get("value")
                if surf and isinstance(val, (int, float)):
                    q_span = find_exact_span(document.text, surf)
                    quants.append(
                        NumericValue(
                            value=float(val),
                            scale=q_obj.get("scale"),
                            unit=q_obj.get("unit"),
                            normalized_value=float(q_obj.get("normalized_value", val)),
                            surface_form=surf,
                            qualifier=q_obj.get("qualifier"),
                            source_span=(q_span.start_char, q_span.end_char) if q_span else (0, 0),
                        )
                    )

            surface_forms = [s.text for s in spans if s.text]
            norm_repr = normalize_text(" ".join(
                part for part in (rf.subject, rf.predicate, rf.object) if part
            )) or None

            fact = SourceFactV2(
                fact_id=f"{document.document_id}_lf_{idx:03d}",
                subject=rf.subject,
                predicate=rf.predicate,
                object=rf.object,
                qualifiers=list(rf.qualifiers),
                polarity=_parse_polarity(rf.polarity),
                modality=_parse_modality(rf.modality),
                attribution=rf.attribution,
                temporal=temps,
                quantities=quants,
                original_surface_forms=surface_forms,
                normalized_representation=norm_repr,
                evidence_spans=spans,
                source_sentence_ids=list(rf.source_sentence_ids),
                extraction_method=ExtractionMethod.LLM,
                confidence=rf.confidence,
                validation_status=ValidationStatus.UNVALIDATED,
                metadata={"model_id": self.backend.model_id},
            )
            facts.append(fact)

        inventory = SourceFactInventory(
            document_id=document.document_id,
            language=doc_lang,
            scripts=doc_scripts,
            extraction_method=ExtractionMethod.LLM,
            facts=facts,
            metadata={"extractor_name": self.name, "model_id": self.backend.model_id},
        )
        validate_inventory_evidence(document.text, inventory, update_facts=True)
        return inventory
