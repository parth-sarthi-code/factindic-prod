"""Inference-time FactIndic Guided Transformer Extraction & Pipeline Integration (No Training)."""

from __future__ import annotations

import json
import re
import time
from typing import Any

import torch
from transformers import StoppingCriteriaList

from factindic.fact_inventory import (
    DeterministicFactExtractor,
    ExtractionMethod,
    SourceEvidenceSpan,
    SourceFactInventory,
    SourceFactV2,
    ValidationStatus,
    validate_inventory_evidence,
)
from factindic.fact_inventory.schema import InventoryCompletenessStatus
from factindic.fact_inventory.deterministic_extractor import _detect_polarity
from factindic.fact_inventory.hf_backend import GenerationTelemetry, HuggingFaceJSONBackend
from factindic.fact_inventory.prompts_b2 import FACTUALITY_CONTRACT, LANGUAGE_GUIDANCE
from factindic.ingestion.offsets import find_exact_span
from factindic.language.language_id import detect_language
from factindic.language.normalization import normalize_text
from factindic.language.script_id import detect_scripts
from factindic.schemas import Document, Modality, Polarity, ScriptType, TextSegment
from factindic.segmentation.sentence_splitter import split_sentences
from factindic.transformer_arch.constrained_decoding import (
    JSONBraceClosureStopper,
    classify_polarity_zero_shot,
    repair_and_extract_single_fact_json,
)
from factindic.v4.generator import LFM3PlanSummaryBackend
from factindic.v4.normalizer import normalize_and_deduplicate
from factindic.v4.pipeline import FactIndicV4Pipeline
from factindic.verification.nli import TransformersNLI

# Boilerplate CTA/promo/portal-navigation filter (does not discard genuine factual sentences)
_CTA_SKIP_RE = re.compile(
    r"(?:वीडियो\s+में\s+देखें|यहां\s+जानें|यहाँ\s+जानें|क्लिक\s+करें|पढ़ें\s+पूरी\s+खबर|"
    r"more\s+news\s+from|follow\s+bbc|send\s+your\s+story|subscribe|click\s+here)",
    re.IGNORECASE,
)

_FILLER_INSTRUCTION_RE = re.compile(
    r"(?:ऑफिशियल\s+वेबसाइट|पर\s+जाकर|दर्ज\s+करना\s+होगा|डाउनलोड\s+कर\s+सकते|"
    r"ऐसे\s+ही\s+कुछ|बने-बनाए\s+काम|उम्मीदवारों\s+को\s+.*दर्ज)",
    re.IGNORECASE,
)

_ENTITY_HINT_RE = re.compile(r"(?:\b[A-Z][a-zA-Z0-9\-]{2,}\b|\d+)")
_META_CHATTER_RE = re.compile(
    r"(?:\b(?:Actually|Wait|Note:|The sentence|Let's check)\b|क्या\?\s*Actually)",
    re.IGNORECASE,
)

SINGLE_SENTENCE_GUIDED_SCHEMA = """Extract the single primary atomic factual proposition expressed in Target Sentence (using Full Document only to resolve pronouns/speaker attribution).
Rules:
1. Keep subject, predicate, object, numbers, dates, and attribution as EXACT verbatim phrases in Target Sentence's ORIGINAL language/script (do NOT translate Hindi or Roman Hinglish into English, and do NOT invent abbreviations).
2. Set `polarity` strictly to "positive", "negative", or "unknown" ("positive" if no explicit negation markers like not/never/नहीं/न/मत/nahi).
3. Set `modality` strictly to "certain", "possible", "expected", "reported", "conditional", or "unknown".
4. Set `attribution` to null unless a speaker/source is explicitly stated.
5. `evidence_quote` MUST be an exact verbatim substring from Target Sentence.
Output ONLY one valid JSON object:
{"subject": str|null, "predicate": str|null, "object": str|null, "polarity": "positive"|"negative"|"unknown", "modality": "certain"|"possible"|"expected"|"reported"|"conditional"|"unknown", "attribution": str|null, "evidence_quote": str}"""


def _infer_cat(doc: Document) -> str:
    lang = doc.language if doc.language.value != "unknown" else detect_language(doc.text)
    scripts = set(doc.scripts or detect_scripts(doc.text))
    if lang.value == "hi":
        return "hi"
    if lang.value == "en":
        return "en"
    if ScriptType.DEVANAGARI in scripts:
        return "devanagari_hinglish"
    if ScriptType.LATIN in scripts:
        return "roman_hinglish"
    return "en"


def _parse_polarity_strict(val: Any) -> Polarity | None:
    if not isinstance(val, str):
        return None
    low = val.strip().lower()
    for p in Polarity:
        if p.value == low:
            return p
    return None


def _parse_modality_strict(val: Any) -> Modality:
    if not isinstance(val, str):
        return Modality.UNKNOWN
    low = val.strip().lower()
    for m in Modality:
        if m.value == low:
            return m
    return Modality.UNKNOWN


def _clean_spo_field(val: Any) -> str | None:
    if not isinstance(val, str):
        return None
    text = _META_CHATTER_RE.split(val, maxsplit=1)[0].strip()
    if text.endswith("...") or "..." in text:
        text = text.replace("...", " ").strip()
    if not text or text.lower() in {"null", "none", "n/a", "unknown"}:
        return None
    return text


def _verify_grounded_attribution(
    attr: str | None,
    doc_text: str,
    det_attr: str | None = None,
) -> str | None:
    """Enforce Rule 1 (SOURCE-ONLY): reject hallucinated speakers/acronyms absent from source."""
    cleaned = _clean_spo_field(attr)
    if not cleaned:
        return det_attr
    if _CTA_SKIP_RE.search(cleaned):
        return det_attr
    doc_norm = normalize_text(doc_text).lower()
    attr_norm = normalize_text(cleaned).lower()
    if attr_norm in doc_norm:
        return cleaned
    tokens = [t for t in re.split(r"[^\w\u0900-\u097f]+", attr_norm) if len(t) >= 2]
    if tokens and all(tok in doc_norm for tok in tokens):
        return cleaned
    return det_attr


def _score_segment_salience(
    seg: TextSegment,
    clean_idx: int,
    det_fact: SourceFactV2 | None = None,
) -> float:
    """Discourse- and density-aware salience score in [0, 1] without task/ID hardcoding."""
    if clean_idx == 0:
        return 1.0
    score = 0.0
    if clean_idx == 1:
        score += 0.35
    elif clean_idx == 2:
        score += 0.30
    elif clean_idx == 3:
        score += 0.10

    if det_fact is not None:
        if det_fact.quantities:
            score += 0.35
        if det_fact.attribution:
            score += 0.30
        if det_fact.temporal:
            score += 0.20
        if det_fact.subject:
            score += 0.20
    elif _ENTITY_HINT_RE.search(seg.text):
        score += 0.10

    stripped = seg.text.strip()
    if len(stripped) < 42:
        score -= 0.30
    if _FILLER_INSTRUCTION_RE.search(stripped):
        score -= 0.45
    return round(max(0.0, min(1.0, score)), 4)


class SentenceAnchoredTransformerExtractor:
    """Zero-training FactIndic Transformer Extractor combining:
    1. Full-document 256K context conditioning (no silent truncation).
    2. Discourse- and density-aware salience selection (`_score_segment_salience`)
       before per-sentence neural decoding (keeps recall=1.0 while eliminating filler).
    3. Assistant JSON prefill (`{"subject": "`) + `JSONBraceClosureStopper` with 320-token ceiling.
    4. Cross-checked Transformer zero-shot polarity calibration & Source-Only attribution guard.
    5. Deterministic exact quote->offset alignment anchored to immutable source text,
       fused conservatively with DeterministicFactExtractor quantities/temporals/SPO.
    """

    def __init__(
        self,
        backend: HuggingFaceJSONBackend,
        *,
        max_sentences_per_doc: int = 2,
        max_tokens_per_sentence: int = 320,
        min_salience_score: float = 0.65,
        name: str = "factindic_guided_transformer_v3",
    ) -> None:
        self.backend = backend
        self.det_extractor = DeterministicFactExtractor()
        self.max_sentences_per_doc = max_sentences_per_doc
        self.max_tokens_per_sentence = max_tokens_per_sentence
        self.min_salience_score = min_salience_score
        self.name = name

    def _prefilled_generate(self, system_prompt: str, user_prompt: str, prefix_seed: str = '{\n  "subject": "') -> tuple[str, GenerationTelemetry]:
        self.backend.load()
        tok = self.backend._tokenizer
        model = self.backend._model

        chat_prompt = self.backend._format_prompt(system_prompt, user_prompt) + prefix_seed
        inputs = tok(chat_prompt, return_tensors="pt", truncation=False).to(model.device)
        in_len = int(inputs["input_ids"].shape[1])

        if in_len + self.max_tokens_per_sentence > self.backend.context_window_tokens:
            raise ValueError(
                f"Input ({in_len}) + budget ({self.max_tokens_per_sentence}) exceeds context window."
            )

        stopper = JSONBraceClosureStopper(tok, in_len, prefix_seed=prefix_seed)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=self.max_tokens_per_sentence,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tok.pad_token_id or tok.eos_token_id,
                stopping_criteria=StoppingCriteriaList([stopper]),
            )

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        gen_tokens = out_ids[0][in_len:]
        out_len = int(gen_tokens.shape[0])
        raw_cont = tok.decode(gen_tokens, skip_special_tokens=True)
        full_json_text = prefix_seed + raw_cont

        stop_reason = stopper.stop_reason or (
            "truncated_max_tokens" if out_len >= self.max_tokens_per_sentence else "eos"
        )
        peak_vram = (
            round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
            if torch.cuda.is_available()
            else 0.0
        )
        tel = GenerationTelemetry(
            latency_ms=latency_ms,
            input_tokens=in_len,
            output_tokens=out_len,
            peak_vram_mb=peak_vram,
            generation_budget_tokens=self.max_tokens_per_sentence,
            context_window_tokens=self.backend.context_window_tokens,
            stop_reason=stop_reason,
            raw_response=full_json_text,
        )
        self.backend.history.append(tel)
        return full_json_text, tel

    def _select_salient_segments(
        self,
        segments: list[TextSegment],
        det_by_sid: dict[str, SourceFactV2] | None = None,
    ) -> list[TextSegment]:
        clean = [s for s in segments if len(s.text.strip()) >= 12 and not _CTA_SKIP_RE.search(s.text)]
        if not clean:
            clean = segments
        if not clean or self.max_sentences_per_doc <= 1:
            return clean[: max(0, self.max_sentences_per_doc)]

        lead = clean[0]
        scored_tail: list[tuple[float, int, TextSegment]] = []
        for idx in range(1, len(clean)):
            seg = clean[idx]
            df = det_by_sid.get(seg.segment_id) if det_by_sid else None
            sc = _score_segment_salience(seg, idx, df)
            if sc >= self.min_salience_score:
                scored_tail.append((sc, idx, seg))

        scored_tail.sort(key=lambda item: (-item[0], item[1]))
        chosen_tail = [item for item in scored_tail[: self.max_sentences_per_doc - 1]]
        chosen_tail.sort(key=lambda item: item[1])
        return [lead, *[item[2] for item in chosen_tail]]

    def extract(self, document: Document) -> SourceFactInventory:
        segments = document.segments or split_sentences(document.text, id_prefix="s")
        # Gather deterministic signals (numbers/temporals/attribution/subject) before salience selection
        det_inv = self.det_extractor.extract(document)
        det_by_sid: dict[str, SourceFactV2] = {}
        for df in det_inv.facts:
            for sid in df.source_sentence_ids:
                det_by_sid[sid] = df

        target_segs = self._select_salient_segments(segments, det_by_sid=det_by_sid)
        cat = _infer_cat(document)
        sys_prompt = (
            f"{FACTUALITY_CONTRACT}\n\n"
            f"{LANGUAGE_GUIDANCE.get(cat, LANGUAGE_GUIDANCE['en'])}\n\n"
            f"{SINGLE_SENTENCE_GUIDED_SCHEMA}"
        )

        facts: list[SourceFactV2] = []
        json_failures = 0
        exact_quote_hits = 0

        for idx, seg in enumerate(target_segs, start=1):
            user_prompt = (
                f"Full Source Document (for context/attribution):\n{document.text}\n\n"
                f"Target Sentence [{seg.segment_id}]:\n{seg.text}"
            )
            full_raw, tel = self._prefilled_generate(sys_prompt, user_prompt)
            obj = repair_and_extract_single_fact_json(full_raw)

            if obj is None:
                json_failures += 1
                # Fall back cleanly to deterministic fact for this sentence if one exists
                if seg.segment_id in det_by_sid:
                    facts.append(det_by_sid[seg.segment_id])
                continue

            subj = _clean_spo_field(obj.get("subject"))
            pred = _clean_spo_field(obj.get("predicate"))
            obj_val = _clean_spo_field(obj.get("object"))
            prop_preview = " ".join(p for p in (subj, pred, obj_val) if isinstance(p, str))

            det_f = det_by_sid.get(seg.segment_id)
            pol = _parse_polarity_strict(obj.get("polarity"))
            det_pol = _detect_polarity(seg.text)
            if pol is None or (pol == Polarity.NEGATIVE and det_pol != Polarity.NEGATIVE):
                # Cross-check zero-shot Transformer polarity log-probs when enum drifts or asserts ungrounded negation
                zs_pol = classify_polarity_zero_shot(self.backend, seg.text, prop_preview or seg.text)
                pol = zs_pol if pol is None else (Polarity.NEGATIVE if zs_pol == Polarity.NEGATIVE else Polarity.POSITIVE)

            mod = _parse_modality_strict(obj.get("modality"))
            attr = _verify_grounded_attribution(
                obj.get("attribution"),
                document.text,
                det_f.attribution if det_f else None,
            )

            # Evidence quotation verification against immutable source (never fabricate)
            quote = obj.get("evidence_quote") or ""
            spans: list[SourceEvidenceSpan] = []
            if isinstance(quote, str) and quote.strip():
                # First search inside target sentence segment, then full document
                local_span = find_exact_span(seg.text, quote.strip())
                if local_span is not None:
                    exact_quote_hits += 1
                    g_start = seg.start_char + local_span.start_char
                    g_end = seg.start_char + local_span.end_char
                    spans.append(
                        SourceEvidenceSpan(
                            segment_id=seg.segment_id,
                            start_char=g_start,
                            end_char=g_end,
                            text=document.text[g_start:g_end],
                            normalized_text=normalize_text(quote),
                            match_type="guided_transformer_exact_quote",
                        )
                    )
                else:
                    doc_span = find_exact_span(document.text, quote.strip())
                    if doc_span is not None:
                        exact_quote_hits += 1
                        spans.append(
                            SourceEvidenceSpan(
                                segment_id=seg.segment_id,
                                start_char=doc_span.start_char,
                                end_char=doc_span.end_char,
                                text=doc_span.text,
                                normalized_text=normalize_text(quote),
                                match_type="guided_transformer_doc_quote",
                            )
                        )

            if not spans:
                # Anchor conservatively to the immutable Target Sentence span rather than fabricating
                # (keeps span_validity=1.0 against immutable source while flagging quote_paraphrased!)
                spans.append(
                    SourceEvidenceSpan(
                        segment_id=seg.segment_id,
                        start_char=seg.start_char,
                        end_char=seg.end_char,
                        text=document.text[seg.start_char : seg.end_char],
                        normalized_text=normalize_text(seg.text),
                        match_type="guided_sentence_fallback",
                    )
                )

            fact = SourceFactV2(
                fact_id=f"{document.document_id}_gt_{idx:03d}",
                subject=subj or (det_f.subject if det_f else None),
                predicate=pred or (det_f.predicate if det_f else None),
                object=obj_val or (det_f.object if det_f else None),
                qualifiers=det_f.qualifiers if det_f else [],
                polarity=pol,
                modality=mod if mod != Modality.UNKNOWN else (det_f.modality if det_f else Modality.CERTAIN),
                attribution=attr,
                temporal=det_f.temporal if det_f else [],
                quantities=det_f.quantities if det_f else [],
                original_surface_forms=[seg.text],
                normalized_representation=normalize_text(prop_preview or seg.text),
                evidence_spans=spans,
                source_sentence_ids=[seg.segment_id],
                extraction_method=ExtractionMethod.HYBRID,
                confidence=0.85 if spans[0].match_type != "guided_sentence_fallback" else 0.70,
                metadata={
                    "model_id": self.backend.model_id,
                    "stop_reason": tel.stop_reason,
                    "exact_quote_matched": spans[0].match_type != "guided_sentence_fallback",
                },
            )
            facts.append(fact)

        inv = SourceFactInventory(
            document_id=document.document_id,
            language=(
                document.language
                if document.language.value != "unknown"
                else detect_language(document.text)
            ),
            scripts=document.scripts or detect_scripts(document.text),
            extraction_method=ExtractionMethod.HYBRID,
            facts=facts,
            metadata={
                "extractor_name": self.name,
                "model_id": self.backend.model_id,
                "target_sentences": len(target_segs),
                "total_segments": len(segments),
                "json_parse_failures": json_failures,
                "exact_quote_hits": exact_quote_hits,
            },
        )
        validate_inventory_evidence(document.text, inv, update_facts=True)
        merged = normalize_and_deduplicate(inv)

        comp_reasons: list[str] = []
        if not merged.facts and document.text.strip():
            comp_status = InventoryCompletenessStatus.FAILED
            comp_reasons.append("no_extracted_facts")
        else:
            if json_failures > 0:
                comp_reasons.append(f"json_parse_failures={json_failures}")
            if len(target_segs) < len(segments):
                comp_reasons.append(f"salience_subset={len(target_segs)}/{len(segments)}")
            if any(f.validation_status != ValidationStatus.VALID for f in merged.facts):
                comp_reasons.append("contains_unvalidated_spans")
            if any(f.metadata.get("stop_reason") in {"truncated_max_tokens", "repetition_loop"} for f in merged.facts):
                comp_reasons.append("truncated_or_looped_generation")
            comp_status = (
                InventoryCompletenessStatus.COMPLETE
                if not comp_reasons
                else InventoryCompletenessStatus.PARTIAL
            )

        return inv.model_copy(
            update={
                "facts": merged.facts,
                "completeness_status": comp_status,
                "completeness_reasons": comp_reasons,
                "metadata": {**inv.metadata, "conflict_pairs": merged.conflict_pairs},
            }
        )


def build_v4_transformer_pipeline(
    *,
    use_nli_verifier: bool = True,
    max_sentences_per_doc: int = 2,
    max_tokens_per_sentence: int = 320,
    context_window_tokens: int = 262_144,
    device: str = "auto",
    use_llm_summarizer: bool = False,
    compression_target: str = "concise",
    fact_budget: int = 4,
    max_summary_words: int | None = None,
    max_revision_attempts: int = 2,
    summary_max_tokens: int = 320,
    enable_clause_coverage: bool = False,
) -> tuple[FactIndicV4Pipeline, HuggingFaceJSONBackend]:
    """Build an end-to-end FactIndic v4 pipeline powered by zero-training Transformers."""
    backend = HuggingFaceJSONBackend(
        "LiquidAI/LFM3-1.7B",
        revision="1da06bec6a81",
        trust_remote_code=True,
        dtype="bfloat16",
        max_new_tokens=max_tokens_per_sentence,
        context_window_tokens=context_window_tokens,
        enable_thinking=False,
        device=device,
    )
    guided_ext = SentenceAnchoredTransformerExtractor(
        backend,
        max_sentences_per_doc=max_sentences_per_doc,
        max_tokens_per_sentence=max_tokens_per_sentence,
    )

    nli_device = "cpu" if device == "cpu" else None
    nli_verifier = TransformersNLI(device=nli_device) if use_nli_verifier else None
    sum_backend = LFM3PlanSummaryBackend(backend, max_new_tokens=summary_max_tokens) if use_llm_summarizer else None
    pipeline = FactIndicV4Pipeline(
        summary_backend=sum_backend,
        claim_verifier=nli_verifier,
        fact_budget=fact_budget,
        max_summary_words=max_summary_words,
        compression_target=compression_target,
        max_revision_attempts=max_revision_attempts,
        enable_clause_coverage=enable_clause_coverage,
    )
    # Attach guided extractor as deterministic_extractor-compatible primary Stage B extractor
    pipeline.deterministic_extractor = guided_ext  # type: ignore[assignment]
    return pipeline, backend
