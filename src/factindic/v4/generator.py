"""Stage E: Grounded summary generation strictly from Stage D CoveragePlan."""

from __future__ import annotations

import hashlib
import re
from typing import Any, Protocol

from factindic.fact_inventory.schema import SourceFactV2
from factindic.language.normalization import normalize_text
from factindic.language.script_id import detect_scripts
from factindic.schemas import LanguageCode, Modality, Polarity, ScriptType
from factindic.summarization.postprocess import clean_generated_summary
from factindic.v4.schemas import CoveragePlan, GeneratedDraftSummary, IngestedDocument

_TOK_RE = re.compile(r"[^\w\u0900-\u097f.]+")
_NUM_RE = re.compile(r"\d+(?:\.\d+)?")
_NEG_CUE_RE = re.compile(r"\b(?:not|no|never|neither|nor|n't|nahi|nahin)\b|नहीं|न(?=$|\s)", re.IGNORECASE)
_HINGLISH_STOP = {
    "aur", "lekin", "kyunki", "isliye", "abhi", "mein", "hain", "hai", "hoga", "hogi",
    "honge", "liye", "wale", "wali", "jahan", "iske", "iska", "unki", "unke", "tarah",
    "jaise", "ke", "ki", "ka", "ko", "se", "par", "bhi", "ek", "ye", "yeh", "wo", "woh",
    "the", "and", "for", "with", "that", "from", "this", "these", "their", "will",
    "depend", "depends", "could", "however", "also", "are", "was", "were", "only",
}

COMPRESSION_PRESETS: dict[str, tuple[int, int]] = {
    "short": (3, 75),
    "concise": (6, 140),
    "detailed": (9, 230),
}

_LANG_STYLE_LABEL: dict[tuple[str, str], str] = {
    ("hi", "Devanagari"): "Hindi in Devanagari script verbatim (do NOT translate to English)",
    ("en", "Latin"): "English in Latin script",
    ("hi_en", "Devanagari"): "Devanagari Hinglish (Hindi Devanagari grammar with source English loanwords; do NOT translate to English)",
    ("hi_en", "Latin"): "Roman Hinglish in Latin script preserving source Hinglish phrasing verbatim (do NOT rewrite into standard English or Devanagari)",
}

PLAN_GENERATION_PROMPT = """You are a strictly fact-grounded multilingual summarizer.
Synthesize ONE fluent, cohesive prose summary strictly from Selected Source Facts and Fact Relationships below.

STRICT RULES:
1. Do NOT add any entity, number, date, URL, cause, or claim not present in Selected Source Facts.
2. Preserve EVERY [MUST KEEP] fact, number, comparison range (e.g., from X to Y), date/period, polarity, proposal-vs-implemented modality, and speaker attribution.
3. Combine related clauses naturally using Fact Relationships (qualifications, conditions, causal links, contrasts) in complete grammatical sentences without copying bracket labels or metadata tags.
4. Preserve the EXACT language and script: {language_instruction}.
5. Compression target: {compression_target} (<= {max_sentences} sentences, ~{max_words} words)."""


def detect_and_clean_repetition(text: str) -> tuple[str, list[str]]:
    """Detect and strip duplicate sentences, echoed trailing phrases, and incomplete trailing fragments."""
    cleaned_raw = clean_generated_summary(text)
    if not cleaned_raw:
        return "", []

    # Split preserving sentence terminators (English '.', Hindi '।', '?', '!')
    raw_parts = [p.strip() for p in re.split(r"(?<=[.।?!])\s+", cleaned_raw) if p.strip()]
    flags: list[str] = []
    kept: list[str] = []
    kept_toks: list[set[str]] = []

    for idx, part in enumerate(raw_parts):
        # 1. Drop incomplete trailing fragment with no terminating punctuation when it echoes previous words
        has_end_punct = part[-1] in ".।?!"
        words = part.split()
        if idx == len(raw_parts) - 1 and not has_end_punct and len(raw_parts) > 1 and len(words) <= 6:
            flags.append("dropped_incomplete_trailing_fragment")
            continue

        # 2. Check echoed trailing phrase from previous sentence (>=2 normalized tokens repeated identically)
        ptoks = _norm_toks(part)
        if kept and ptoks:
            # If the new sentence is just an echoed suffix/NP (e.g. "applicable registration requirements.")
            if len(words) <= 6 and not re.search(r"\b(?:is|are|was|were|will|depend|depends|increased|decreased|hai|hain|hoga)\b|(?:था|है|हैं)", part, re.IGNORECASE):
                if ptoks.issubset(kept_toks[-1]):
                    flags.append("dropped_echoed_trailing_phrase")
                    continue

            # Near-duplicate whole-sentence check
            dup = any(
                (len(ptoks & kt) / len(ptoks | kt)) >= 0.72
                for kt in kept_toks
                if ptoks | kt
            )
            if dup:
                flags.append("dropped_duplicate_proposition")
                continue

        # 3. Strip repeated intra-sentence trailing clause echo after semicolon/comma
        if ", " in part:
            sub_parts = part.rsplit(", ", 1)
            tail_words = sub_parts[1].strip(".। ").lower().split()
            if len(tail_words) >= 2 and " ".join(tail_words) in sub_parts[0].lower():
                part = sub_parts[0].strip() + ("." if part.endswith(".") else "।" if part.endswith("।") else "")
                flags.append("stripped_repeated_clause_tail")

        kept.append(part)
        kept_toks.append(_norm_toks(part))

    return clean_generated_summary(" ".join(kept)), flags


class SummaryTextBackend(Protocol):
    model_id: str

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        ...


class LFM3PlanSummaryBackend:
    """Reuses an already-loaded HuggingFaceJSONBackend for Stage E grounded synthesis."""

    def __init__(self, hf_backend: Any, *, max_new_tokens: int = 320) -> None:
        self.hf_backend = hf_backend
        self.model_id = hf_backend.model_id
        self.max_new_tokens = max_new_tokens

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        return self.hf_backend.generate_text(
            system_prompt,
            user_prompt,
            max_new_tokens=self.max_new_tokens,
        )


def _norm_toks(text: str) -> set[str]:
    norm = normalize_text(text).lower()
    toks = {t.strip(".") for t in _TOK_RE.split(norm) if len(t.strip(".")) > 1}
    toks.update(_NUM_RE.findall(norm))
    return toks


def _detect_expressed_facts(plan: CoveragePlan, summary_text: str) -> tuple[list[str], list[str]]:
    """Measure which selected/critical facts are actually expressed vs omitted in generated prose."""
    sum_toks = _norm_toks(summary_text)
    s_nums = set(_NUM_RE.findall(normalize_text(summary_text)))
    expressed: list[str] = []
    omitted: list[str] = []
    seen: set[str] = set()
    for rf in [*plan.selected_facts, *plan.unselected_facts]:
        fid = rf.fact.fact_id
        if fid in seen:
            continue
        seen.add(fid)
        f = rf.fact
        ftoks = _norm_toks(f.normalized_representation or " ".join(f.original_surface_forms))
        ov = (len(ftoks & sum_toks) / len(ftoks)) if ftoks else 0.0
        num_ok = (
            all(
                all(n in s_nums for n in _NUM_RE.findall(normalize_text(q.surface_form)))
                for q in f.quantities
            )
            if f.quantities
            else True
        )
        if ov >= 0.45 and num_ok:
            if f.polarity == Polarity.NEGATIVE and not _NEG_CUE_RE.search(summary_text):
                omitted.append(fid)
                continue
            expressed.append(fid)
        elif rf.selected or rf.must_not_omit:
            omitted.append(fid)
    return expressed, omitted


def _uncertainty_prefix(fact: SourceFactV2, lang: LanguageCode, script: ScriptType) -> str:
    if fact.attribution and fact.modality == Modality.REPORTED:
        return ""
    if fact.modality in {Modality.POSSIBLE, Modality.EXPECTED, Modality.CONDITIONAL}:
        if lang == LanguageCode.HINDI or script == ScriptType.DEVANAGARI:
            return "संभावित रूप से "
        if lang == LanguageCode.HI_EN and script == ScriptType.LATIN:
            return "Shayad "
        return "Possibly "
    return ""


def _attach_attribution(
    text: str, attribution: str | None, lang: LanguageCode, script: ScriptType
) -> str:
    if not attribution:
        return text
    attr = attribution.strip()
    if not attr or attr.lower() in text.lower():
        return text
    if lang == LanguageCode.HINDI or script == ScriptType.DEVANAGARI:
        return f"{attr} के अनुसार, {text}"
    if lang == LanguageCode.HI_EN and script == ScriptType.LATIN:
        return f"{attr} ke mutabik, {text}"
    return f"According to {attr}, {text}"


def _render_fact_sentence(fact: SourceFactV2, lang: LanguageCode, script: ScriptType) -> str:
    """Render a single verified SourceFactV2 conservatively from its immutable source form."""
    if fact.original_surface_forms:
        base = fact.original_surface_forms[0].strip()
        if base:
            return _attach_attribution(base, fact.attribution, lang, script)
    parts = [p for p in (fact.subject, fact.predicate, fact.object) if p]
    body = " ".join(parts).strip()
    if not body:
        return ""
    prefix = _uncertainty_prefix(fact, lang, script)
    body = _attach_attribution(body, fact.attribution, lang, script)
    return f"{prefix}{body}".strip()


class GroundedPlanSummarizer:
    """Generates summaries conditioned on Stage D CoveragePlan (offline or LLM backend)."""

    def __init__(
        self,
        *,
        llm_backend: SummaryTextBackend | None = None,
        max_sentences: int | None = None,
        max_words: int | None = None,
        compression_target: str = "concise",
    ) -> None:
        self.llm_backend = llm_backend
        preset = COMPRESSION_PRESETS.get(compression_target, (6, 140))
        self.compression_target = compression_target
        self.max_sentences = max_sentences if max_sentences is not None else preset[0]
        self.max_words = max_words if max_words is not None else preset[1]

    def _deterministic_synthesize(
        self,
        plan: CoveragePlan,
        lang: LanguageCode,
        script: ScriptType,
        *,
        max_sentences: int | None = None,
        max_words: int | None = None,
    ) -> tuple[str, list[str], list[str]]:
        sent_cap = max_sentences or self.max_sentences
        word_cap = max_words or self.max_words
        sentences: list[str] = []
        seen_sids: set[str] = set()
        word_count = 0
        used_actual: list[str] = []

        # Group sibling clauses from same sentence cleanly while avoiding redundant repetition
        by_sent: dict[str, list[SourceFactV2]] = {}
        ordered_facts = [rf.fact for rf in plan.selected_facts]
        for f in ordered_facts:
            sid = f.source_sentence_ids[0] if f.source_sentence_ids else f.fact_id
            by_sent.setdefault(sid, []).append(f)

        for f in ordered_facts:
            sid = f.source_sentence_ids[0] if f.source_sentence_ids else f.fact_id
            if sid in seen_sids and len(by_sent.get(sid, [])) > 1:
                continue
            group = by_sent.get(sid, [f])
            if len(group) > 1:
                seen_sids.add(sid)
                # Synthesize multi-clause sentence segments coherently in source order
                group_sorted = sorted(
                    group,
                    key=lambda gf: gf.evidence_spans[0].start_char if gf.evidence_spans else 0,
                )
                pieces: list[str] = []
                for gf in group_sorted:
                    gtxt = (gf.original_surface_forms[0].strip() if gf.original_surface_forms else _render_fact_sentence(gf, lang, script)).strip()
                    if gtxt and not any(gtxt.lower() in p.lower() or p.lower() in gtxt.lower() for p in pieces):
                        pieces.append(gtxt.rstrip(",;"))
                sent = ", ".join(p[:-1] if (i < len(pieces) - 1 and p.endswith((".","।"))) else p for i, p in enumerate(pieces))
                group_attr = next((gf.attribution for gf in group_sorted if gf.attribution), None)
                sent = _attach_attribution(sent, group_attr, lang, script)
                if sent and not sent.endswith((".", "।", "!", "?")):
                    sent += "।" if (lang == LanguageCode.HINDI or script == ScriptType.DEVANAGARI) else "."
                for gf in group_sorted:
                    used_actual.append(gf.fact_id)
            else:
                sent = _render_fact_sentence(f, lang, script)
                if sent and not sent.endswith((".", "।", "!", "?")):
                    sent += "।" if (lang == LanguageCode.HINDI or script == ScriptType.DEVANAGARI) else "."
                used_actual.append(f.fact_id)

            if not sent:
                continue
            has_critical = any(
                rf.must_not_omit
                for rf in plan.selected_facts
                if rf.fact.fact_id in {gf.fact_id for gf in group}
            )
            words = sent.split()
            max_s = sent_cap + (2 if has_critical else 0)
            max_w = word_cap + (15 if has_critical else 0)
            if len(sentences) >= max_s:
                break
            if sentences and word_count + len(words) > max_w:
                break
            sentences.append(sent)
            word_count += len(words)

        joined, rep_flags = detect_and_clean_repetition(" ".join(sentences))
        return joined, list(dict.fromkeys(used_actual)), rep_flags

    def generate(
        self,
        ingested: IngestedDocument,
        plan: CoveragePlan,
        *,
        target_language: LanguageCode | None = None,
        target_script: ScriptType | None = None,
        compression_target: str | None = None,
    ) -> GeneratedDraftSummary:
        lang = target_language or ingested.language
        script = target_script or (ingested.scripts[0] if ingested.scripts else ScriptType.OTHER)
        comp = compression_target or plan.compression_target or self.compression_target
        preset = COMPRESSION_PRESETS.get(comp)
        eff_sents = preset[0] if (compression_target and preset) else self.max_sentences
        eff_words = plan.compression_budget if (compression_target and plan.compression_budget) else (preset[1] if (compression_target and preset) else self.max_words)

        selected = plan.selected_facts[: max(eff_sents + 3, len(plan.selected_facts))]
        used_ids = [rf.fact.fact_id for rf in selected]

        if not selected:
            # Fallback conservatively to lead source segment only if plan had 0 validated facts
            lead = ingested.document.segments[0].text if ingested.document.segments else ""
            text, rep_flags = detect_and_clean_repetition(lead)
            exp_ids, om_ids = _detect_expressed_facts(plan, text)
            return GeneratedDraftSummary(
                document_id=ingested.document.document_id,
                text=text,
                target_language=lang,
                target_scripts=[script],
                used_fact_ids=[],
                expressed_fact_ids=exp_ids,
                omitted_fact_ids=om_ids,
                compression_target=comp,
                generator_name="grounded_plan_empty_fallback",
                metadata={"fallback": "lead_segment", "repetition_flags": rep_flags},
            )

        if self.llm_backend is not None:
            lang_desc = _LANG_STYLE_LABEL.get(
                (lang.value, script.value),
                f"{lang.value} ({script.value} script) without translating",
            )
            sys_prompt = PLAN_GENERATION_PROMPT.format(
                language_instruction=lang_desc,
                compression_target=comp,
                max_sentences=eff_sents,
                max_words=eff_words,
            )
            prompt_sha = hashlib.sha256(sys_prompt.encode("utf-8")).hexdigest()
            fact_lines = []
            for rf in selected:
                f = rf.fact
                src_text = f.original_surface_forms[0] if f.original_surface_forms else (f.normalized_representation or "")
                notes: list[str] = []
                if rf.must_not_omit:
                    notes.append("MUST KEEP")
                if f.attribution:
                    notes.append(f"Attribution: {f.attribution}")
                if f.polarity == Polarity.NEGATIVE:
                    notes.append("Negative / Not implemented")
                elif f.modality in {Modality.POSSIBLE, Modality.CONDITIONAL}:
                    notes.append("Possible")
                tag_str = f" ({'; '.join(notes)})" if notes else ""
                fact_lines.append(f"- [{f.fact_id}]{tag_str}: {src_text}")
            rel_lines = [
                f"- {r.source_fact_id} --{r.relationship_type.value}--> {r.target_fact_id}"
                for r in (plan.dependency_relations or [])[:12]
                if r.source_fact_id in used_ids or r.target_fact_id in used_ids
            ]
            rel_block = ("\n\nFact Relationships:\n" + "\n".join(rel_lines)) if rel_lines else ""
            user_prompt = "Selected Source Facts ONLY:\n" + "\n".join(fact_lines) + rel_block
            fallback_reason: str | None = None
            rep_flags: list[str] = []
            try:
                raw = self.llm_backend.generate(sys_prompt, user_prompt)
                text, rep_flags = detect_and_clean_repetition(raw)
                leaked_meta = any(
                    tok in (text or "").lower()
                    for tok in ("certain and positive", "polarity=", "modality=", "tier=", "[must keep")
                )
                if not text:
                    fallback_reason = "empty_llm_summary_output"
                elif leaked_meta:
                    fallback_reason = "leaked_prompt_metadata"
                else:
                    # Script preservation gate (when target_language wasn't overridden for translation)
                    out_scripts = set(detect_scripts(text))
                    if target_language is None:
                        if (lang == LanguageCode.HINDI or script == ScriptType.DEVANAGARI) and ScriptType.DEVANAGARI not in out_scripts:
                            fallback_reason = "script_drift_expected_devanagari"
                        elif lang == LanguageCode.HI_EN and script == ScriptType.LATIN and ScriptType.DEVANAGARI in out_scripts:
                            fallback_reason = "script_drift_expected_roman_hinglish"
                        elif lang == LanguageCode.HI_EN and script == ScriptType.LATIN:
                            src_toks = _norm_toks(ingested.document.text)
                            out_long = {
                                t.strip(".")
                                for t in _TOK_RE.split(normalize_text(text).lower())
                                if len(t.strip(".")) >= 5 and t.strip(".") not in _HINGLISH_STOP
                            }
                            novel_hinglish = [t for t in out_long if t not in src_toks and not any(t[:5] in s for s in src_toks)]
                            if len(novel_hinglish) >= 2:
                                fallback_reason = f"ungrounded_hinglish_tokens:{','.join(sorted(novel_hinglish)[:4])}"

                    if fallback_reason is None:
                        exp_ids, om_ids = _detect_expressed_facts(plan, text)
                        min_req = max(1, (len(selected) + 1) // 2)
                        om_set = set(om_ids)
                        missing_crit = [
                            rf.fact.fact_id
                            for rf in selected
                            if rf.must_not_omit and rf.fact.fact_id in om_set
                        ]
                        if missing_crit and comp != "short":
                            fallback_reason = f"omitted_critical_facts:{','.join(missing_crit)}"
                        elif len(exp_ids) < min_req:
                            fallback_reason = f"insufficient_selected_fact_expression:{len(exp_ids)}/{len(selected)}"
                        else:
                            return GeneratedDraftSummary(
                                document_id=ingested.document.document_id,
                                text=text,
                                target_language=lang,
                                target_scripts=[script],
                                used_fact_ids=used_ids,
                                expressed_fact_ids=exp_ids,
                                omitted_fact_ids=om_ids,
                                compression_target=comp,
                                generator_name=f"llm_clause_plan:{self.llm_backend.model_id}",
                                prompt_sha256=prompt_sha,
                                model_id=self.llm_backend.model_id,
                                metadata={"repetition_flags": rep_flags, "fallback_used": False},
                            )
            except Exception as exc:
                fallback_reason = f"{type(exc).__name__}:{exc}"

            det_text, det_used, det_rep = self._deterministic_synthesize(
                plan, lang, script, max_sentences=eff_sents, max_words=eff_words
            )
            exp_ids, om_ids = _detect_expressed_facts(plan, det_text)
            return GeneratedDraftSummary(
                document_id=ingested.document.document_id,
                text=det_text,
                target_language=lang,
                target_scripts=[script],
                used_fact_ids=det_used,
                expressed_fact_ids=exp_ids,
                omitted_fact_ids=om_ids,
                compression_target=comp,
                generator_name="deterministic_clause_synthesizer_v2_fallback",
                metadata={
                    "fallback_reason": fallback_reason,
                    "fallback_used": True,
                    "repetition_flags": det_rep,
                },
            )

        # Deterministic clause-grounded synthesizer (zero external hallucination risk)
        det_text, used_actual, det_rep = self._deterministic_synthesize(
            plan, lang, script, max_sentences=eff_sents, max_words=eff_words
        )
        exp_ids, om_ids = _detect_expressed_facts(plan, det_text)
        return GeneratedDraftSummary(
            document_id=ingested.document.document_id,
            text=det_text,
            target_language=lang,
            target_scripts=[script],
            used_fact_ids=used_actual,
            expressed_fact_ids=exp_ids,
            omitted_fact_ids=om_ids,
            compression_target=comp,
            generator_name="deterministic_clause_synthesizer_v2",
            metadata={"fallback_used": False, "repetition_flags": det_rep},
        )
