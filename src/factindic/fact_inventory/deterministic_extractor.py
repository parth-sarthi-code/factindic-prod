"""Deterministic baseline extractor for Source Fact Inventory (Stage B2).

Extracts entities/subjects, quantities, units, temporal expressions, attribution,
polarity, and modality per source sentence while preserving exact document offsets
and keeping unknown fields as None/UNKNOWN.
"""

from __future__ import annotations

import re

from factindic.extraction.numbers import extract_numbers
from factindic.extraction.temporal import extract_temporal_expressions
from factindic.fact_inventory.schema import (
    ExtractionMethod,
    SourceEvidenceSpan,
    SourceFactInventory,
    SourceFactV2,
)
from factindic.fact_inventory.validator import validate_inventory_evidence
from factindic.language.language_id import detect_language
from factindic.language.normalization import normalize_text
from factindic.language.script_id import detect_scripts
from factindic.schemas import Document, Modality, Polarity
from factindic.segmentation.sentence_splitter import split_sentences

_NEGATION_RE = re.compile(
    r"(?:(?<=^)|(?<=[\s,.;:!?\"'“‘(]))"
    r"(?:not|never|no|neither|nor|cannot|can't|didn't|doesn't|don't|won't|wouldn't|"
    r"couldn't|shouldn't|isn't|aren't|wasn't|weren't|"
    r"नहीं|नही|मत|न|"
    r"nahi|nahin|na|mat)"
    r"(?=$|[\s,.;:!?\"'”’)।])",
    re.IGNORECASE,
)

_UNCERTAIN_MODALITY_RE = re.compile(
    r"(?:(?<=^)|(?<=[\s,.;:!?]))"
    r"(?:may|might|could|possibly|probably|perhaps|likely|expected|allegedly|"
    r"शायद|संभव|संभवतः|उम्मीद|कथित|लगभग|shayad|ummeed)"
    r"(?=$|[\s,.;:!?।])",
    re.IGNORECASE,
)

_CONDITIONAL_RE = re.compile(
    r"(?:(?<=^)|(?<=[\s,.;:!?]))(?:if|unless|provided that|यदि|अगर|agar|yadi)(?=$|[\s,.;:!?।])",
    re.IGNORECASE,
)

# Attribution patterns capturing speaker/source
_EN_ATTR_RE = re.compile(
    r"(?:according\s+to\s+(?P<acc>[A-Z][A-Za-z0-9.\- ]{1,50}?)(?=[,;:]|\s+(?:the|a|an|in|on|at)\b|$)|"
    r"(?P<spk>[A-Z][A-Za-z0-9.\- ]{1,50}?)\s+(?:said|stated|announced|claimed|reported|alleged|told\s+reporters)\b)",
)

_HI_ATTR_RE = re.compile(
    r"(?:(?P<spk>[^\s,।.][^,।.]{1,50}?)\s+ने\s+(?:कहा|बताया|दावा\s+किया|घोषणा\s+की|आरोप\s+लगाया)\b|"
    r"(?P<acc>[^\s,।.][^,।.]{1,50}?)\s+के\s+अनुसार\b)"
)

_HINGLISH_ATTR_RE = re.compile(
    r"(?:(?P<spk>[A-Za-z0-9.\- ]{2,50}?)\s+ne\s+(?:kaha|bataya|claim\s+kiya|announce\s+kiya)\b|"
    r"(?P<acc>[A-Za-z0-9.\- ]{2,50}?)\s+ke\s+anusar\b)",
    re.IGNORECASE,
)

# Lightweight English/Hindi capitalized or ne-marked subject + predicate patterns
_EN_SV_RE = re.compile(
    r"^\s*(?P<subj>[A-Z][A-Za-z0-9&.\-]*(?:\s+[A-Z][A-Za-z0-9&.\-]*){0,4})\s+"
    r"(?P<pred>(?:is|are|was|were|has|have|had|will|would|can|could|announced|launched|won|lost|reported|approved|signed|passed|increased|decreased|cut|raised|killed|arrested|visited|met)\b[^,.;!?]*)"
)

_HI_NE_SUBJ_RE = re.compile(r"^\s*(?P<subj>[^,।.]{2,60}?)\s+ने\s+(?P<rest>.+)$")
_HINGLISH_NE_SUBJ_RE = re.compile(r"^\s*(?P<subj>[A-Za-z0-9.\- ]{2,50}?)\s+ne\s+(?P<rest>.+)$", re.IGNORECASE)

_UNIT_TOKENS_RE = re.compile(
    r"\b(?:percent|percentage\s+points?|crores?|lakhs?|millions?|billions?|rupees?|inr|usd|dollars?|"
    r"km|kilometers?|kg|tonnes?|mw|gw|years?|months?|days?)\b|"
    r"%|₹|\$|€|करोड़|लाख|हज़ार|हजार|रुपये|रुपए|प्रतिशत",
    re.IGNORECASE,
)


def _extract_attribution(sentence: str) -> str | None:
    for pattern in (_EN_ATTR_RE, _HI_ATTR_RE, _HINGLISH_ATTR_RE):
        m = pattern.search(sentence)
        if m:
            val = (m.groupdict().get("spk") or m.groupdict().get("acc") or "").strip(" ,:;।.")
            if val:
                return val
    return None


def _detect_polarity(sentence: str) -> Polarity:
    if _NEGATION_RE.search(sentence):
        return Polarity.NEGATIVE
    return Polarity.POSITIVE


def _detect_modality(sentence: str, attribution: str | None) -> Modality:
    if _CONDITIONAL_RE.search(sentence):
        return Modality.CONDITIONAL
    if _UNCERTAIN_MODALITY_RE.search(sentence):
        return Modality.POSSIBLE
    if attribution:
        return Modality.REPORTED
    return Modality.CERTAIN


def _extract_spo_hints(sentence: str) -> tuple[str | None, str | None, str | None]:
    """Extract conservative subject/predicate/object hints; leave unknown as None."""
    m_en = _EN_SV_RE.match(sentence)
    if m_en:
        subj = m_en.group("subj").strip()
        pred_full = m_en.group("pred").strip(" .")
        parts = pred_full.split(None, 1)
        pred = parts[0] if parts else None
        obj = parts[1].strip() if len(parts) > 1 and parts[1].strip() else None
        return subj, pred, obj

    m_hi = _HI_NE_SUBJ_RE.match(sentence)
    if m_hi:
        subj = m_hi.group("subj").strip()
        rest = m_hi.group("rest").strip(" ।.")
        return subj, rest if rest else None, None

    m_hg = _HINGLISH_NE_SUBJ_RE.match(sentence)
    if m_hg:
        subj = m_hg.group("subj").strip()
        rest = m_hg.group("rest").strip(" .")
        return subj, rest if rest else None, None

    return None, None, None


class DeterministicFactExtractor:
    """Rule- and pattern-based baseline for Stage 3 Source Fact Inventory."""

    name: str = "deterministic_baseline_v1"

    def extract(self, document: Document) -> SourceFactInventory:
        sentences = split_sentences(document.text)
        doc_lang = (
            document.language
            if document.language.value != "unknown"
            else detect_language(document.text)
        )
        doc_scripts = document.scripts or detect_scripts(document.text)

        facts: list[SourceFactV2] = []
        fact_counter = 0

        for seg in sentences:
            sent_text = seg.text
            nums = extract_numbers(sent_text)
            temps = extract_temporal_expressions(sent_text, reference_date=document.reference_date)
            attribution = _extract_attribution(sent_text)
            subj, pred, obj = _extract_spo_hints(sent_text)

            # Project local sentence spans to immutable document offsets
            doc_nums = [
                n.model_copy(
                    update={
                        "source_span": (
                            seg.start_char + n.source_span[0],
                            seg.start_char + n.source_span[1],
                        )
                    }
                )
                for n in nums
            ]
            doc_temps = [
                t.model_copy(
                    update={
                        "source_span": (
                            seg.start_char + t.source_span[0],
                            seg.start_char + t.source_span[1],
                        )
                    }
                )
                for t in temps
            ]

            qualifiers: list[str] = []
            for n in doc_nums:
                if n.qualifier and n.qualifier not in qualifiers:
                    qualifiers.append(n.qualifier)
            for u_match in _UNIT_TOKENS_RE.finditer(sent_text):
                tok = u_match.group(0)
                if tok not in qualifiers and len(qualifiers) < 6:
                    qualifiers.append(tok)

            polarity = _detect_polarity(sent_text)
            modality = _detect_modality(sent_text, attribution)

            # Emit a fact when sentence carries structured signals (SPO, numbers, dates, or attribution)
            if subj or doc_nums or doc_temps or attribution:
                fact_counter += 1
                fact = SourceFactV2(
                    fact_id=f"{document.document_id}_df_{fact_counter:03d}",
                    subject=subj,
                    predicate=pred,
                    object=obj,
                    qualifiers=qualifiers,
                    polarity=polarity,
                    modality=modality,
                    attribution=attribution,
                    temporal=doc_temps,
                    quantities=doc_nums,
                    original_surface_forms=[sent_text],
                    normalized_representation=normalize_text(sent_text),
                    evidence_spans=[
                        SourceEvidenceSpan(
                            segment_id=seg.segment_id,
                            start_char=seg.start_char,
                            end_char=seg.end_char,
                            text=document.text[seg.start_char : seg.end_char],
                            normalized_text=normalize_text(sent_text),
                            match_type="deterministic_sentence",
                        )
                    ],
                    source_sentence_ids=[seg.segment_id],
                    extraction_method=ExtractionMethod.DETERMINISTIC,
                    confidence=0.65 if (subj and (doc_nums or doc_temps or pred)) else 0.50,
                )
                facts.append(fact)

        inventory = SourceFactInventory(
            document_id=document.document_id,
            language=doc_lang,
            scripts=doc_scripts,
            extraction_method=ExtractionMethod.DETERMINISTIC,
            facts=facts,
            metadata={"extractor_name": self.name, "sentence_count": len(sentences)},
        )
        validate_inventory_evidence(document.text, inventory, update_facts=True)
        return inventory
