"""Comprehensive document-level Source Fact Inventory extraction for full-context LLMs (LFM3 256K)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Protocol

from pydantic import BaseModel, Field

from factindic.fact_inventory.hf_backend import detect_repetition_loop, strip_thinking_and_extract_json
from factindic.fact_inventory.llm_extractor import RawLLMInventoryPayload, StructuredLLMFactExtractor
from factindic.fact_inventory.prompts_b2 import build_prompt
from factindic.fact_inventory.schema import (
    ExtractionMethod,
    SourceFactInventory,
    SourceFactV2,
    ValidationStatus,
)
from factindic.fact_inventory.validator import validate_inventory_evidence
from factindic.language.language_id import detect_language
from factindic.language.normalization import normalize_text
from factindic.language.script_id import detect_scripts
from factindic.schemas import Document, ScriptType, TextSegment
from factindic.segmentation.sentence_splitter import split_sentences

_TOKEN_RE = re.compile(r"[^\w\u0900-\u097f]+")

DOCUMENT_UNDERSTANDING_PROMPT = """Analyze the complete source article before fact extraction.
Produce a concise structured JSON outline preserving exact surface entities and dependencies:
{"entities": [str], "events": [str], "chronology": [str], "relationships": [str], "attributions": [str], "contextual_dependencies": [str]}
Output ONLY valid JSON."""


class ComprehensiveBackend(Protocol):
    model_id: str
    context_window_tokens: int
    history: list[Any]

    def count_tokens(self, text: str) -> int:
        ...

    def generate_json(
        self, system_prompt: str, user_prompt: str, *, max_new_tokens: int | None = None
    ) -> str:
        ...


@dataclass(frozen=True)
class ExtractionBudgetConfig:
    """Task- and document-volume-aware generation budget (removes fixed 640/1024 caps)."""

    context_window_tokens: int = 262_144
    understanding_min_tokens: int = 512
    understanding_max_tokens: int = 2048
    batch_base_tokens: int = 1536
    tokens_per_sentence: int = 140
    batch_max_tokens: int = 8192
    max_batches: int = 4
    max_resume_retries: int = 2

    def compute_understanding_budget(self, source_tokens: int) -> int:
        scaled = 384 + int(source_tokens * 0.25)
        return max(self.understanding_min_tokens, min(self.understanding_max_tokens, scaled))

    def compute_extraction_budget(self, remaining_sentences: int, remaining_tokens: int) -> int:
        scaled = max(
            self.batch_base_tokens,
            remaining_sentences * self.tokens_per_sentence,
            int(remaining_tokens * 2.0),
        )
        return min(self.batch_max_tokens, scaled)


class DocumentUnderstanding(BaseModel):
    entities: list[str] = Field(default_factory=list)
    events: list[str] = Field(default_factory=list)
    chronology: list[str] = Field(default_factory=list)
    relationships: list[str] = Field(default_factory=list)
    attributions: list[str] = Field(default_factory=list)
    contextual_dependencies: list[str] = Field(default_factory=list)


class InventoryReconciliationReport(BaseModel):
    document_id: str
    source_tokens: int
    context_window_tokens: int
    fits_single_context: bool
    batches_executed: int
    successful_batches: int = 0
    failed_batches: int = 0
    understanding_ok: bool
    truncated_batches: list[int] = Field(default_factory=list)
    repetition_loop_batches: list[int] = Field(default_factory=list)
    malformed_batches: list[int] = Field(default_factory=list)
    salvaged_batches: list[int] = Field(default_factory=list)
    total_source_sentences: int = 0
    covered_sentence_ids: list[str] = Field(default_factory=list)
    missed_sentence_ids: list[str] = Field(default_factory=list)
    unresolved_fact_ids: list[str] = Field(default_factory=list)
    sentence_coverage_ratio: float = 0.0
    parse_ok: bool = False
    extraction_ok: bool = False
    is_complete_inventory: bool = False
    prompt_sha256: str | None = None
    warnings: list[str] = Field(default_factory=list)


def _norm_tokens(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.split(normalize_text(text).lower()) if len(t) > 1}


def _infer_category(document: Document) -> str:
    lang = (
        document.language
        if document.language.value != "unknown"
        else detect_language(document.text)
    )
    scripts = set(document.scripts or detect_scripts(document.text))
    if lang.value == "hi":
        return "hi"
    if lang.value == "en":
        return "en"
    if ScriptType.DEVANAGARI in scripts:
        return "devanagari_hinglish"
    if ScriptType.LATIN in scripts:
        return "roman_hinglish"
    return "en"


def salvage_complete_facts_from_truncated_json(raw: str) -> list[dict[str, Any]]:
    """Recover complete brace-balanced fact objects from a truncated `{\"facts\": [...]` response."""
    cleaned = strip_thinking_and_extract_json(raw)
    idx = cleaned.find('"facts"')
    if idx == -1:
        return []
    arr_start = cleaned.find("[", idx)
    if arr_start == -1:
        return []

    salvaged: list[dict[str, Any]] = []
    pos = arr_start + 1
    n = len(cleaned)
    while pos < n:
        obj_start = cleaned.find("{", pos)
        if obj_start == -1:
            break
        depth = 0
        in_str = False
        esc = False
        end_idx = -1
        for i in range(obj_start, n):
            ch = cleaned[i]
            if esc:
                esc = False
                continue
            if ch == "\\" and in_str:
                esc = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if not in_str:
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        end_idx = i
                        break
        if end_idx == -1:
            break
        try:
            obj = json.loads(cleaned[obj_start : end_idx + 1])
            if isinstance(obj, dict):
                salvaged.append(obj)
        except Exception:
            pass
        pos = end_idx + 1
    return salvaged


def reconcile_inventory_coverage(
    document: Document,
    segments: list[TextSegment],
    facts: list[SourceFactV2],
    *,
    source_tokens: int,
    context_window_tokens: int,
    batches_executed: int,
    successful_batches: int,
    failed_batches: int,
    understanding_ok: bool,
    truncated_batches: list[int],
    repetition_loop_batches: list[int],
    malformed_batches: list[int],
    salvaged_batches: list[int] | None = None,
    parse_ok: bool = False,
    prompt_sha256: str | None = None,
) -> InventoryReconciliationReport:
    """Audit extracted facts against every source sentence and enforce strict completeness."""
    covered: list[str] = []
    missed: list[str] = []
    unresolved: list[str] = [
        f.fact_id for f in facts if f.validation_status != ValidationStatus.VALID
    ]

    valid_facts = [f for f in facts if f.validation_status == ValidationStatus.VALID]
    for seg in segments:
        seg_toks = _norm_tokens(seg.text)
        matched = False
        for f in valid_facts:
            for sp in f.evidence_spans:
                if max(sp.start_char, seg.start_char) < min(sp.end_char, seg.end_char):
                    matched = True
                    break
            if matched:
                break
            f_toks = _norm_tokens(f.normalized_representation or " ".join(f.original_surface_forms))
            if seg_toks and f_toks and (len(seg_toks & f_toks) / len(seg_toks) >= 0.55):
                matched = True
                break
        if matched:
            covered.append(seg.segment_id)
        else:
            missed.append(seg.segment_id)

    ratio = round(len(covered) / len(segments), 4) if segments else 1.0
    warnings: list[str] = []
    if not understanding_ok:
        warnings.append("understanding_pass_failed")
    if truncated_batches:
        warnings.append(f"truncated_batches={truncated_batches}")
    if repetition_loop_batches:
        warnings.append(f"repetition_loop_batches={repetition_loop_batches}")
    if malformed_batches:
        warnings.append(f"malformed_batches={malformed_batches}")
    if missed:
        warnings.append(f"missed_sentences={len(missed)}/{len(segments)}")
    if unresolved:
        warnings.append(f"unresolved_facts={len(unresolved)}")

    # Consistent, strict completeness policy:
    # A parsed response or even 100% sentence match does NOT mark complete if understanding or
    # any batch failed, looped, truncated, had unresolved facts, or missed sentences.
    extraction_ok = len(valid_facts) > 0
    is_complete = (
        understanding_ok
        and parse_ok
        and extraction_ok
        and not truncated_batches
        and not repetition_loop_batches
        and not malformed_batches
        and len(missed) == 0
        and len(unresolved) == 0
    )

    return InventoryReconciliationReport(
        document_id=document.document_id,
        source_tokens=source_tokens,
        context_window_tokens=context_window_tokens,
        fits_single_context=source_tokens < context_window_tokens,
        batches_executed=batches_executed,
        successful_batches=successful_batches,
        failed_batches=failed_batches,
        understanding_ok=understanding_ok,
        truncated_batches=truncated_batches,
        repetition_loop_batches=repetition_loop_batches,
        malformed_batches=malformed_batches,
        salvaged_batches=salvaged_batches or [],
        total_source_sentences=len(segments),
        covered_sentence_ids=covered,
        missed_sentence_ids=missed,
        unresolved_fact_ids=unresolved,
        sentence_coverage_ratio=ratio,
        parse_ok=parse_ok,
        extraction_ok=extraction_ok,
        is_complete_inventory=is_complete,
        prompt_sha256=prompt_sha256,
        warnings=warnings,
    )


class ComprehensiveLLMFactExtractor:
    """Full-context document-understanding + P1-grounded batched + reconciled extractor."""

    def __init__(
        self,
        backend: ComprehensiveBackend,
        *,
        budget_config: ExtractionBudgetConfig | None = None,
        model_key: str = "lfm3",
        name: str | None = None,
    ) -> None:
        self.backend = backend
        self.budget_config = budget_config or ExtractionBudgetConfig(
            context_window_tokens=getattr(backend, "context_window_tokens", 262_144)
        )
        self.model_key = model_key
        self.name = name or f"comprehensive_llm:{backend.model_id}"

    def _build_batch_inputs(
        self,
        document: Document,
        p1_system_prompt: str,
        understanding: DocumentUnderstanding | None,
        committed_facts: list[SourceFactV2],
        uncovered_segments: list[TextSegment],
        batch_num: int,
    ) -> tuple[str, str]:
        """Batch 1 uses exact proven frozen P1 input structure; follow-up batches resume missed spans."""
        if batch_num == 1:
            user_prompt = (
                f"Document ID: {document.document_id}\n"
                f"Reference Date: {document.reference_date or 'unknown'}\n"
                f"Article Text:\n{document.text}"
            )
            return p1_system_prompt, user_prompt

        follow_sys = (
            f"{p1_system_prompt}\n\n"
            "Follow-up coverage pass: Do NOT repeat facts already committed below. "
            "Extract ONLY missing propositions from the uncovered sentences, or output "
            '{"facts": []} if everything is covered.'
        )
        outline_part = (
            f"Document Understanding Outline:\n{understanding.model_dump_json()}\n\n"
            if understanding is not None
            else ""
        )
        committed_lines = [
            f"- {f.original_surface_forms[0] if f.original_surface_forms else f.normalized_representation}"
            for f in committed_facts[-25:]
        ]
        uncovered_hint = "\n".join(f"[{s.segment_id}] {s.text}" for s in uncovered_segments)
        user_prompt = (
            f"Document ID: {document.document_id}\n"
            f"Reference Date: {document.reference_date or 'unknown'}\n"
            f"{outline_part}"
            f"Already Committed Facts ({len(committed_facts)}):\n"
            + ("\n".join(committed_lines) if committed_lines else "None.")
            + f"\n\nUncovered Sentences To Extract:\n{uncovered_hint}\n\n"
            f"Complete Immutable Article Text:\n{document.text}"
        )
        return follow_sys, user_prompt

    def _dedup_batch_facts(
        self, new_facts: list[SourceFactV2], committed: list[SourceFactV2]
    ) -> list[SourceFactV2]:
        seen = {
            (
                (f.normalized_representation or "").strip().lower(),
                tuple((sp.start_char, sp.end_char) for sp in f.evidence_spans),
            )
            for f in committed
        }
        unique: list[SourceFactV2] = []
        for f in new_facts:
            key = (
                (f.normalized_representation or "").strip().lower(),
                tuple((sp.start_char, sp.end_char) for sp in f.evidence_spans),
            )
            if key not in seen:
                seen.add(key)
                unique.append(f)
        return unique

    def extract_comprehensive(
        self, document: Document
    ) -> tuple[SourceFactInventory, DocumentUnderstanding | None, InventoryReconciliationReport]:
        """Run full-context understanding, exact-P1 batched extraction, salvage/resume, and reconciliation."""
        segments = document.segments or split_sentences(document.text, id_prefix="s")
        source_tokens = self.backend.count_tokens(document.text)
        fits_single = source_tokens < self.budget_config.context_window_tokens

        cat = _infer_category(document)
        p1_spec = build_prompt("P1", model_key=self.model_key, category=cat)

        # Step 1: Document-understanding pass over complete immutable source
        understanding: DocumentUnderstanding | None = None
        understanding_ok = False
        try:
            u_budget = self.budget_config.compute_understanding_budget(source_tokens)
            raw_u = self.backend.generate_json(
                DOCUMENT_UNDERSTANDING_PROMPT,
                f"Complete Source Article:\n{document.text}",
                max_new_tokens=u_budget,
            )
            understanding = DocumentUnderstanding.model_validate(
                json.loads(strip_thinking_and_extract_json(raw_u))
            )
            understanding_ok = True
        except Exception:
            understanding = None

        # Step 2: Batched extraction starting with exact frozen P1 prompt
        committed_facts: list[SourceFactV2] = []
        truncated_batches: list[int] = []
        loop_batches: list[int] = []
        malformed_batches: list[int] = []
        salvaged_batches: list[int] = []
        successful_batches = 0
        failed_batches = 0
        any_parse_ok = False

        uncovered = list(segments)
        resumes_used = 0
        batch_idx = 0

        while batch_idx < self.budget_config.max_batches:
            batch_idx += 1
            sys_p, user_p = self._build_batch_inputs(
                document, p1_spec.system_prompt, understanding, committed_facts, uncovered, batch_idx
            )
            rem_tokens = sum(max(12, len(s.text) // 3) for s in uncovered) if uncovered else 128
            budget = self.budget_config.compute_extraction_budget(len(uncovered), rem_tokens)

            hist_before = len(self.backend.history)
            raw_json = self.backend.generate_json(sys_p, user_p, max_new_tokens=budget)
            tel = self.backend.history[-1] if len(self.backend.history) > hist_before else None

            stop_reason = getattr(tel, "stop_reason", "eos") if tel else "eos"
            hit_loop = stop_reason == "repetition_loop" or detect_repetition_loop(raw_json)
            hit_trunc = stop_reason == "truncated_max_tokens"
            if hit_loop:
                loop_batches.append(batch_idx)
            if hit_trunc:
                truncated_batches.append(batch_idx)

            payload: RawLLMInventoryPayload | None = None
            effective_json = raw_json
            try:
                payload = RawLLMInventoryPayload.model_validate(
                    json.loads(strip_thinking_and_extract_json(raw_json))
                )
                any_parse_ok = True
            except Exception:
                malformed_batches.append(batch_idx)
                salvaged_objs = salvage_complete_facts_from_truncated_json(raw_json)
                if salvaged_objs:
                    try:
                        payload = RawLLMInventoryPayload.model_validate({"facts": salvaged_objs})
                        effective_json = json.dumps({"facts": salvaged_objs}, ensure_ascii=False)
                        salvaged_batches.append(batch_idx)
                        any_parse_ok = True
                    except Exception:
                        payload = None

            if payload is None:
                failed_batches += 1
                if resumes_used < self.budget_config.max_resume_retries and uncovered:
                    resumes_used += 1
                    continue
                break

            if hit_loop or hit_trunc:
                failed_batches += 1
            else:
                successful_batches += 1

            if not payload.facts:
                break

            class _StaticJSON:
                model_id = self.backend.model_id

                def generate_json(self, _s: str, _u: str) -> str:
                    return effective_json

            batch_inv = StructuredLLMFactExtractor(_StaticJSON()).extract(document)
            new_unique = self._dedup_batch_facts(batch_inv.facts, committed_facts)
            for idx, f in enumerate(new_unique, start=1):
                committed_facts.append(
                    f.model_copy(
                        update={"fact_id": f"{document.document_id}_b{batch_idx}_{idx:03d}"}
                    )
                )

            prelim = reconcile_inventory_coverage(
                document,
                segments,
                committed_facts,
                source_tokens=source_tokens,
                context_window_tokens=self.budget_config.context_window_tokens,
                batches_executed=batch_idx,
                successful_batches=successful_batches,
                failed_batches=failed_batches,
                understanding_ok=understanding_ok,
                truncated_batches=truncated_batches,
                repetition_loop_batches=loop_batches,
                malformed_batches=malformed_batches,
                salvaged_batches=salvaged_batches,
                parse_ok=any_parse_ok,
                prompt_sha256=p1_spec.sha256,
            )
            missed_set = set(prelim.missed_sentence_ids)
            uncovered = [s for s in segments if s.segment_id in missed_set]
            # Stop cleanly if Batch 1 was clean and covered everything
            if not uncovered and not hit_loop and not hit_trunc:
                break
            # If truncated/looped but sentences remain, allow bounded resume
            if (hit_loop or hit_trunc) and uncovered:
                if resumes_used < self.budget_config.max_resume_retries:
                    resumes_used += 1
                    continue
                break
            if not uncovered:
                break

        # Step 3: Deterministic merge & contradiction preservation
        raw_inv = SourceFactInventory(
            document_id=document.document_id,
            language=(
                document.language
                if document.language.value != "unknown"
                else detect_language(document.text)
            ),
            scripts=document.scripts or detect_scripts(document.text),
            extraction_method=ExtractionMethod.LLM,
            facts=committed_facts,
        )
        validate_inventory_evidence(document.text, raw_inv, update_facts=True)
        from factindic.v4.normalizer import normalize_and_deduplicate

        merged = normalize_and_deduplicate(raw_inv)
        final_inv = raw_inv.model_copy(update={"facts": merged.facts})

        reconciliation = reconcile_inventory_coverage(
            document,
            segments,
            final_inv.facts,
            source_tokens=source_tokens,
            context_window_tokens=self.budget_config.context_window_tokens,
            batches_executed=batch_idx,
            successful_batches=successful_batches,
            failed_batches=failed_batches,
            understanding_ok=understanding_ok,
            truncated_batches=truncated_batches,
            repetition_loop_batches=loop_batches,
            malformed_batches=malformed_batches,
            salvaged_batches=salvaged_batches,
            parse_ok=any_parse_ok,
            prompt_sha256=p1_spec.sha256,
        )
        final_inv.metadata = {
            "extractor_name": self.name,
            "model_id": self.backend.model_id,
            "prompt_sha256": p1_spec.sha256,
            "fits_single_context": fits_single,
            "source_tokens": source_tokens,
            "conflict_pairs": merged.conflict_pairs,
            "reconciliation": reconciliation.model_dump(mode="json"),
        }
        return final_inv, understanding, reconciliation

    def extract(self, document: Document) -> SourceFactInventory:
        inv, _, _ = self.extract_comprehensive(document)
        return inv
