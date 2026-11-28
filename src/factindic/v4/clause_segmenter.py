"""Smart multilingual clause segmentation & conservative proposition reconstruction."""

from __future__ import annotations

import re

from factindic.extraction.numbers import extract_numbers
from factindic.extraction.temporal import extract_temporal_expressions
from factindic.fact_inventory.deterministic_extractor import (
    _detect_polarity,
    _extract_attribution,
    _extract_spo_hints,
)
from factindic.fact_inventory.schema import (
    ExtractionMethod,
    SourceEvidenceSpan,
    SourceFactInventory,
    SourceFactV2,
    ValidationStatus,
)
from factindic.fact_inventory.validator import validate_inventory_evidence
from factindic.language.language_id import detect_language
from factindic.language.normalization import normalize_text
from factindic.language.script_id import detect_scripts
from factindic.schemas import Document, Modality, Polarity, TextSegment
from factindic.v4.schemas import ClauseType, ClauseUnit

# Attributive sentence lead phrases preserving exact attribution & split offset
_LEAD_ATTR_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"^(?P<attr>According\s+to\s+[^,]{3,90}),\s+(?P<rest>.+)$", re.IGNORECASE),
    re.compile(r"^(?P<attr>[^,।]{4,110}?(?:के\s+अनुसार|रिपोर्ट\s+के\s+अनुसार))\s*,\s*(?P<rest>.+)$"),
    re.compile(r"^(?P<attr>रिपोर्ट\s+में\s+यह\s+भी\s+उल्लेख\s+किया\s+गया)\s+(?:कि\s+)?(?P<rest>.+)$"),
    re.compile(r"^(?P<attr>[^,]{4,100}?ke\s+mutabik)\s*,\s*(?P<rest>.+)$", re.IGNORECASE),
]

# Subordinate discourse markers that genuinely mark separate clauses (not NP coordination!)
_SUB_BOUNDARY_PATTERNS: list[tuple[re.Pattern[str], ClauseType, str]] = [
    (re.compile(r",\s+(?=(?:while|whereas|although|though)\b)", re.IGNORECASE), ClauseType.CONCESSIVE, "subordinate_contrast"),
    (re.compile(r",\s+(?=despite\b)", re.IGNORECASE), ClauseType.CONCESSIVE, "concessive_context"),
    (re.compile(r"\bamid\s+(?=[a-z])", re.IGNORECASE), ClauseType.CAUSAL, "causal_context"),
    (re.compile(r",\s+(?=because\b)", re.IGNORECASE), ClauseType.CAUSAL, "causal_explanation"),
    (re.compile(r",\s+(?=which\s+(?:was|is|were|are|marked|led|caused|resulted|depends)\b)", re.IGNORECASE), ClauseType.RELATIVE, "relative_modifier"),
    (re.compile(r",\s+(?=marking\b)", re.IGNORECASE), ClauseType.ELABORATES if hasattr(ClauseType, "ELABORATES") else ClauseType.TEMPORAL, "temporal_milestone"),
    (re.compile(r",\s+(?=whose\b)", re.IGNORECASE), ClauseType.RELATIVE, "relative_modifier"),
    (re.compile(r",\s+(?=potentially\b)", re.IGNORECASE), ClauseType.QUALIFICATION, "uncertain_qualification"),
    (re.compile(r";\s+"), ClauseType.COORDINATED, "semicolon_clause"),
    (re.compile(r",\s+(?=जबकि(?=$|[\s,।.]))"), ClauseType.CONCESSIVE, "concessive_clause"),
    (re.compile(r",\s+(?=जिसका(?=$|[\s,।.]))"), ClauseType.CAUSAL, "causal_relative"),
    (re.compile(r",\s+(?=लेकिन(?=$|[\s,।.]))"), ClauseType.CONTRAST, "contrastive_risk"),
    (re.compile(r"(?<=\s)(?=यदि(?=$|\s)|अगर(?=$|\s))"), ClauseType.CONDITIONAL, "conditional_scope"),
    (re.compile(r",\s+(?=क्योंकि(?=$|[\s,।.]))"), ClauseType.CAUSAL, "causal_explanation"),
    (re.compile(r"\s+and\s+(?=changed\s+its\b)", re.IGNORECASE), ClauseType.COORDINATED, "coordinated_action"),
    (re.compile(r"\s+(?=jo\s+(?:saal|mahine|din|workers|platforms|rules)\b)", re.IGNORECASE), ClauseType.RELATIVE, "relative_condition"),
    (re.compile(r",\s+(?=kyunki\b)", re.IGNORECASE), ClauseType.CAUSAL, "causal_explanation"),
    (re.compile(r"\s+(?=par\s+depend\b)", re.IGNORECASE), ClauseType.QUALIFICATION, "dependency_qualification"),
]

_LEAD_COND_PATTERNS: list[tuple[re.Pattern[str], ClauseType]] = [
    (re.compile(r"^(?:However|Although|Despite|Even\s+though)\b[^,]{6,90},\s+", re.IGNORECASE), ClauseType.CONCESSIVE),
    (re.compile(r"^(?:If|Unless|Provided\s+that|When)\b[^,]{6,90},\s+", re.IGNORECASE), ClauseType.CONDITIONAL),
    (re.compile(r"^(?:हालांकि|यद्यपि|यदि|अगर|[^,।]{3,80}?\s+के\s+बावजूद)\s*,?\s*"), ClauseType.CONCESSIVE),
    (re.compile(r"^(?:Therefore|Thus|Isliye|Isi\s+wajah\s+se|Is\s+wajah\s+se)\b\s*,?\s*", re.IGNORECASE), ClauseType.CAUSAL),
]

# Lexical verb / finite predication hints (helps avoid slicing coordinated NPs)
_PREDICATE_HINT_RE = re.compile(
    r"\b(?:is|are|was|were|be|been|has|have|had|will|would|could|may|might|can|should|"
    r"increased|decreased|revised|voted|changed|stated|said|affected|affect|depend|depends|"
    r"proposed|propose|highlighted|highlights|marking|expanding|expand|remained|"
    r"kaam|karte|kahi|gayi|gaye|pad|sakta|sakti|hain|hai|tha|the|hoti|hota|bana|karegi|karega|samajhna)\b|"
    r"(?:किया|कहा|दर्ज|दी|देखा|गई|गया|हुई|हुआ|बढ़ा|बनी|था|थी|थे|है|हैं|सकते|सकता|सकती|करेगा|होगा|होंगे|दिया)",
    re.IGNORECASE,
)

# Semantic markers mapped onto importance signals
_PROPOSAL_MODALITY_RE = re.compile(
    r"\b(?:propos(?:e|ed|al)|draft\s+framework|not\s+yet\s+implemented|nahi\s+hoga|subject\s+to|"
    r"will\s+depend|depend\s+karegi|depend\s+karega|potentially|could|may|might|"
    r"प्रस्तावित|संभावित|सकते\s+हैं|सकता\s+है|अनिश्चितताओं)\b",
    re.IGNORECASE,
)
_QUALIFICATION_RE = re.compile(
    r"\b(?:subject\s+to|will\s+depend\s+on|depend\s+karegi|depend\s+karega|registration\s+requirements|"
    r"final\s+rules|eligibility|terms|timing|not\s+yet|already\s+implemented.*nahi|"
    r"शर्तों|नियमों|के\s+बावजूद|पर\s+निर्भर)\b",
    re.IGNORECASE,
)
_RANGE_DELTA_RE = re.compile(
    r"(?:\bfrom\s+\d+(?:\.\d+)?%?\s+to\s+\d+(?:\.\d+)?%?|by\s+\d+(?:\.\d+)?\s*(?:basis\s+points|bps|%)\s+to\s+\d+(?:\.\d+)?%?|"
    r"से\s+\d+(?:\.\d+)?%?\s+से|\d+(?:\.\d+)?\s*(?:प्रतिशत|%|दिन|din|basis\s+points))",
    re.IGNORECASE,
)
_STAKEHOLDER_RE = re.compile(
    r"\b(?:RBI|MPC|Government|central\s+bank|delivery\s+partners|gig\s+workers|workers|borrowers|"
    r"consumers|customers|users|banks|lenders|regulators|platforms|home\s+loans|personal\s+loans|automobile\s+loans|"
    r"खाद्य|ईंधन|विनिर्माण|सेवा|रिज़र्व\s+बैंक|आरबीआई|सरकार|बैंक|उपभोक्ता|ग्राहक|कर्मचारी)\b|"
    r"\b[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})+\b",
    re.IGNORECASE,
)


_GENERIC_EN_CLAUSE_RE = re.compile(
    r"^\s*(?P<subj>.{2,85}?)\s+(?P<pred>(?:is|are|was|were|will\s+depend|depend|depends|could|may|might|voted|changed|reflected|highlights|highlight|revised|increased|decreased)\b.+)$",
    re.IGNORECASE,
)
_GENERIC_HI_CLAUSE_RE = re.compile(
    r"^\s*(?P<subj>.{2,85}?)\s+(?P<pred>(?:में|ने|की|का|के)\s+[^।]+|(?:तेजी\s+से\s+बढ़ा|बनी\s+रही|बना\s+हुआ\s+है|दर्ज\s+की\s+गई|समर्थन\s+दिया|देखी\s+गई|पैदा\s+कर\s+सकते\s+हैं).*)$"
)
_GENERIC_HG_CLAUSE_RE = re.compile(
    r"^\s*(?P<subj>.{2,95}?)\s+(?P<pred>(?:mein|par|ki|ka|ke|ne|ko)\s+.+|(?:depend\s+kareg\w*|samajhna|hain|hai|hoti\s+hai|bana\s+hua\s+hai).*)$",
    re.IGNORECASE,
)


def _extract_clause_spo(surf: str, ctype: ClauseType) -> tuple[str | None, str | None, str | None]:
    subj, pred, obj = _extract_spo_hints(surf)
    if subj and pred:
        return subj, pred, obj
    # Try general clause-level predicate split across EN / HI / Roman Hinglish
    for pat in (_GENERIC_EN_CLAUSE_RE, _GENERIC_HI_CLAUSE_RE, _GENERIC_HG_CLAUSE_RE):
        m = pat.match(surf)
        if m:
            s = m.group("subj").strip(" ,।.")
            p_full = m.group("pred").strip(" ,।.")
            if s and p_full:
                parts = p_full.split(None, 2)
                if len(parts) >= 3:
                    return s, " ".join(parts[:2]), parts[2]
                return s, p_full, None
    # Non-main subordinate clause (amid..., marking..., potentially..., jo ...) gets predicate anchor
    if ctype != ClauseType.MAIN and len(surf.split()) >= 3:
        toks = surf.strip(" ,।.").split(None, 2)
        return toks[0], " ".join(toks[1:]) if len(toks) > 1 else toks[0], None
    return subj, pred, obj


def _has_finite_predicate(text: str) -> bool:
    return bool(_PREDICATE_HINT_RE.search(text))


def _clause_signals(text: str, ctype: ClauseType) -> list[str]:
    sigs: list[str] = []
    if ctype != ClauseType.MAIN:
        sigs.append(f"clause_type:{ctype.value}")
    if extract_numbers(text):
        sigs.append("has_quantity")
    if _RANGE_DELTA_RE.search(text):
        sigs.append("has_comparison_or_threshold")
    if extract_temporal_expressions(text):
        sigs.append("has_temporal")
    if _PROPOSAL_MODALITY_RE.search(text):
        sigs.append("proposal_or_uncertainty_modality")
    if _QUALIFICATION_RE.search(text):
        sigs.append("has_qualification")
    if _STAKEHOLDER_RE.search(text):
        sigs.append("has_named_stakeholder")
    return sigs


def _infer_clause_modality(text: str, attribution: str | None, ctype: ClauseType) -> Modality:
    low = text.lower()
    if any(w in low for w in ("if ", "unless ", "subject to", "depend on", "depend kareg", "agar ", "यदि", "अगर", "पर निर्भर")):
        return Modality.CONDITIONAL
    if _PROPOSAL_MODALITY_RE.search(text) or ctype in {ClauseType.CONDITIONAL, ClauseType.QUALIFICATION}:
        return Modality.POSSIBLE
    if attribution or ctype == ClauseType.ATTRIBUTIVE:
        return Modality.REPORTED
    return Modality.CERTAIN


def _clean_attr_entity(raw_attr: str) -> str:
    cleaned = raw_attr.strip(" ,।.")
    if "रिपोर्ट में यह भी उल्लेख किया गया" in cleaned:
        return "रिपोर्ट"
    for marker in (" के अनुसार", " की रिपोर्ट के अनुसार", " ke mutabik", "According to ", "according to "):
        if marker.lower() in cleaned.lower():
            idx = cleaned.lower().find(marker.lower())
            if idx == 0:
                cleaned = cleaned[len(marker) :].strip()
            else:
                cleaned = cleaned[:idx].strip()
    return cleaned or raw_attr.strip(" ,।.")


def _segment_single_sentence(
    seg: TextSegment,
    source_text: str,
    counter: int,
) -> tuple[list[ClauseUnit], int]:
    """Conservatively split a sentence into grounded ClauseUnits preserving exact source offsets."""
    units: list[ClauseUnit] = []
    text = seg.text
    if not text.strip():
        return units, counter

    cursor_local = 0
    parent_id: str | None = None
    doc_attr: str | None = _extract_attribution(text)

    # 1. Attributive or concessive sentence prefix (e.g. "According to X, ..." / "Report ke mutabik, ...")
    for pat in _LEAD_ATTR_PATTERNS:
        m = pat.match(text)
        if m and m.group("rest").strip():
            attr_raw = m.group("attr")
            a_s = seg.start_char + m.start("attr")
            a_e = seg.start_char + m.end("attr")
            rest_start_local = m.start("rest")
            if a_e - a_s >= 6 and _has_finite_predicate(m.group("rest")):
                counter += 1
                attr_cid = f"{seg.segment_id}_c{counter:02d}"
                cleaned_attr = _clean_attr_entity(attr_raw)
                doc_attr = cleaned_attr or doc_attr
                temps_attr = [t.surface_form for t in extract_temporal_expressions(attr_raw)]
                units.append(
                    ClauseUnit(
                        clause_id=attr_cid,
                        source_sentence_id=seg.segment_id,
                        source_start=a_s,
                        source_end=a_e,
                        exact_surface_text=source_text[a_s:a_e],
                        clause_type=ClauseType.ATTRIBUTIVE,
                        grammatical_role="attribution_frame",
                        attribution=cleaned_attr,
                        polarity=Polarity.POSITIVE,
                        modality=Modality.REPORTED,
                        temporal_scope=temps_attr[0] if temps_attr else None,
                        importance_signals=_clause_signals(attr_raw, ClauseType.ATTRIBUTIVE),
                        confidence=0.88,
                        extraction_status="extracted",
                    )
                )
                parent_id = attr_cid
                cursor_local = rest_start_local
            break

    rem_text = text[cursor_local:]
    rem_base = seg.start_char + cursor_local

    # Check leading conditional/causal discourse marker without chopping NP subjects
    lead_ctype = ClauseType.MAIN
    for cpat, lc_type in _LEAD_COND_PATTERNS:
        lm = cpat.match(rem_text)
        if lm:
            lead_ctype = lc_type
            break

    # 2. Internal sub-clause split points (only where genuine predicate exists on both sides)
    split_points: list[tuple[int, ClauseType, str]] = []
    for pat, ctype, role in _SUB_BOUNDARY_PATTERNS:
        for m in pat.finditer(rem_text):
            pos = m.start()
            # Keep boundaries well inside the sentence so neither fragment is tiny/orphan
            if pos >= 20 and len(rem_text) - pos >= 20:
                left_slice = rem_text[:pos].strip(" ,;")
                right_slice = rem_text[m.end() :].strip(" ,;")
                # Guard against splitting coordinated NP lists (e.g. "A aur B")
                if (
                    len(left_slice.split()) >= 4
                    and len(right_slice.split()) >= 4
                    and _has_finite_predicate(left_slice)
                    and (_has_finite_predicate(right_slice) or ctype in {ClauseType.CONCESSIVE, ClauseType.CAUSAL, ClauseType.QUALIFICATION})
                ):
                    split_points.append((pos, ctype, role))

    # Keep ordered, well-separated split boundaries
    split_points.sort(key=lambda x: x[0])
    filtered_splits: list[tuple[int, ClauseType, str]] = []
    for pos, ctype, role in split_points:
        if not filtered_splits or pos - filtered_splits[-1][0] >= 24:
            filtered_splits.append((pos, ctype, role))

    if not filtered_splits:
        c_start = rem_base
        c_end = seg.end_char
        # Trim leading/trailing whitespace strictly inside exact span
        while c_start < c_end and source_text[c_start].isspace():
            c_start += 1
        while c_end > c_start and source_text[c_end - 1].isspace():
            c_end -= 1
        surf = source_text[c_start:c_end]
        is_qual = bool(_QUALIFICATION_RE.search(surf))
        final_type = ClauseType.QUALIFICATION if (lead_ctype == ClauseType.MAIN and is_qual) else lead_ctype
        subj, pred, obj = _extract_clause_spo(surf, final_type)
        temps = [t.surface_form for t in extract_temporal_expressions(surf)]
        counter += 1
        cid = f"{seg.segment_id}_c{counter:02d}"
        units.append(
            ClauseUnit(
                clause_id=cid,
                source_sentence_id=seg.segment_id,
                parent_clause_id=parent_id,
                source_start=c_start,
                source_end=c_end,
                exact_surface_text=surf,
                clause_type=final_type,
                grammatical_role="primary_proposition" if parent_id is None else "attributed_proposition",
                subject=subj,
                predicate=pred,
                object=obj,
                attribution=doc_attr,
                polarity=_detect_polarity(surf),
                modality=_infer_clause_modality(surf, doc_attr, final_type),
                temporal_scope=temps[0] if temps else None,
                conditional_scope=surf if final_type in {ClauseType.CONDITIONAL, ClauseType.QUALIFICATION} else None,
                qualification_parent=parent_id if final_type == ClauseType.QUALIFICATION else None,
                importance_signals=_clause_signals(surf, final_type),
                confidence=0.82 if not filtered_splits else 0.72,
                extraction_status="extracted" if len(units) > 0 else "no_split",
            )
        )
        return units, counter

    # Emit primary clause + subordinate clauses anchored identically to source_text
    prev = 0
    main_cid: str | None = None
    segments_meta = [(0, lead_ctype, "primary_proposition"), *filtered_splits]
    for i, (start_idx, ctype, role) in enumerate(segments_meta):
        end_idx = segments_meta[i + 1][0] if i + 1 < len(segments_meta) else len(rem_text)
        raw_s = rem_base + start_idx
        raw_e = rem_base + end_idx
        while raw_s < raw_e and (source_text[raw_s].isspace() or source_text[raw_s] in ",;"):
            raw_s += 1
        while raw_e > raw_s and (source_text[raw_e - 1].isspace() or source_text[raw_e - 1] in ",;"):
            raw_e -= 1
        if raw_e <= raw_s:
            continue
        surf = source_text[raw_s:raw_e]
        subj, pred, obj = _extract_clause_spo(surf, ctype)
        temps = [t.surface_form for t in extract_temporal_expressions(surf)]
        counter += 1
        cid = f"{seg.segment_id}_c{counter:02d}"
        if i == 0:
            main_cid = cid
        eff_parent = parent_id if i == 0 else main_cid
        units.append(
            ClauseUnit(
                clause_id=cid,
                source_sentence_id=seg.segment_id,
                parent_clause_id=eff_parent,
                source_start=raw_s,
                source_end=raw_e,
                exact_surface_text=surf,
                clause_type=ctype,
                grammatical_role=role,
                subject=subj,
                predicate=pred,
                object=obj,
                attribution=doc_attr,
                polarity=_detect_polarity(surf),
                modality=_infer_clause_modality(surf, doc_attr, ctype),
                temporal_scope=temps[0] if temps else None,
                conditional_scope=surf if ctype in {ClauseType.CONDITIONAL, ClauseType.QUALIFICATION} else None,
                causal_parent=main_cid if ctype == ClauseType.CAUSAL else None,
                contrast_parent=main_cid if ctype in {ClauseType.CONCESSIVE, ClauseType.CONTRAST} else None,
                qualification_parent=main_cid if ctype in {ClauseType.QUALIFICATION, ClauseType.RELATIVE, ClauseType.CONDITIONAL} else None,
                importance_signals=_clause_signals(surf, ctype),
                confidence=0.84 if _has_finite_predicate(surf) else 0.65,
                extraction_status="extracted",
            )
        )
        prev = end_idx

    return units, counter


def segment_document_clauses(document: Document) -> list[ClauseUnit]:
    """Decompose all sentences in a Document into offset-validated ClauseUnits."""
    from factindic.segmentation.sentence_splitter import split_sentences

    segments = document.segments or split_sentences(document.text, id_prefix="s")
    clauses: list[ClauseUnit] = []
    counter = 0
    for seg in segments:
        seg_clauses, counter = _segment_single_sentence(seg, document.text, counter)
        clauses.extend(seg_clauses)
    return clauses


def reconstruct_clause_facts(
    document: Document,
    clauses: list[ClauseUnit],
) -> SourceFactInventory:
    """Reconstruct evidence-grounded SourceFactV2 items from ClauseUnits without fabrication."""
    lang = document.language if document.language.value != "unknown" else detect_language(document.text)
    scripts = document.scripts or detect_scripts(document.text)

    # Map attributive frame clause -> sentence attribution & temporal scope
    attr_by_cid = {c.clause_id: c for c in clauses if c.clause_type == ClauseType.ATTRIBUTIVE}

    facts: list[SourceFactV2] = []
    idx = 0
    for cu in clauses:
        # Standalone attributive frame ("According to X,") is attached onto its target clause unless it holds temporal/report identity itself
        if cu.clause_type == ClauseType.ATTRIBUTIVE:
            has_child = any(other.parent_clause_id == cu.clause_id for other in clauses)
            if has_child:
                continue

        nums = extract_numbers(cu.exact_surface_text)
        temps = extract_temporal_expressions(cu.exact_surface_text, reference_date=document.reference_date)
        doc_nums = [
            n.model_copy(update={"source_span": (cu.source_start + n.source_span[0], cu.source_start + n.source_span[1])})
            for n in nums
        ]
        doc_temps = [
            t.model_copy(update={"source_span": (cu.source_start + t.source_span[0], cu.source_start + t.source_span[1])})
            for t in temps
        ]

        # Inherit attribution/temporal scope from attributive parent clause if missing locally
        attr = cu.attribution
        if cu.parent_clause_id and cu.parent_clause_id in attr_by_cid:
            p_cu = attr_by_cid[cu.parent_clause_id]
            attr = attr or p_cu.attribution
            if p_cu.temporal_scope and not any(p_cu.temporal_scope in t.surface_form for t in doc_temps):
                p_temps = extract_temporal_expressions(p_cu.exact_surface_text, reference_date=document.reference_date)
                doc_temps.extend(
                    t.model_copy(update={"source_span": (p_cu.source_start + t.source_span[0], p_cu.source_start + t.source_span[1])})
                    for t in p_temps
                )

        # Skip tiny fragment unless it holds structured quantity, temporal, qualification, or finite predicate
        has_substance = bool(
            cu.subject
            or cu.predicate
            or doc_nums
            or doc_temps
            or _has_finite_predicate(cu.exact_surface_text)
            or _QUALIFICATION_RE.search(cu.exact_surface_text)
        )
        if not has_substance:
            continue

        qualifiers: list[str] = []
        if _QUALIFICATION_RE.search(cu.exact_surface_text):
            qualifiers.append("qualified_or_conditional")
        if _PROPOSAL_MODALITY_RE.search(cu.exact_surface_text):
            qualifiers.append("proposed_or_uncertain")
        if _RANGE_DELTA_RE.search(cu.exact_surface_text):
            qualifiers.append("numerical_change_or_threshold")

        idx += 1
        facts.append(
            SourceFactV2(
                fact_id=f"{document.document_id}_cl_{idx:03d}",
                subject=cu.subject,
                predicate=cu.predicate,
                object=cu.object,
                qualifiers=qualifiers,
                polarity=cu.polarity if cu.polarity != Polarity.UNKNOWN else _detect_polarity(cu.exact_surface_text),
                modality=cu.modality if cu.modality != Modality.UNKNOWN else _infer_clause_modality(cu.exact_surface_text, attr, cu.clause_type),
                attribution=attr,
                temporal=doc_temps,
                quantities=doc_nums,
                original_surface_forms=[cu.exact_surface_text],
                normalized_representation=normalize_text(cu.exact_surface_text),
                evidence_spans=[
                    SourceEvidenceSpan(
                        segment_id=cu.source_sentence_id,
                        start_char=cu.source_start,
                        end_char=cu.source_end,
                        text=document.text[cu.source_start : cu.source_end],
                        normalized_text=normalize_text(cu.exact_surface_text),
                        match_type=f"clause_{cu.clause_type.value}",
                    )
                ],
                source_sentence_ids=[cu.source_sentence_id],
                extraction_method=ExtractionMethod.HYBRID,
                confidence=cu.confidence,
                metadata={
                    "clause_id": cu.clause_id,
                    "clause_type": cu.clause_type.value,
                    "parent_clause_id": cu.parent_clause_id,
                    "causal_parent": cu.causal_parent,
                    "contrast_parent": cu.contrast_parent,
                    "qualification_parent": cu.qualification_parent,
                    "importance_signals": list(cu.importance_signals),
                },
            )
        )

    inv = SourceFactInventory(
        document_id=document.document_id,
        language=lang,
        scripts=scripts,
        extraction_method=ExtractionMethod.HYBRID,
        facts=facts,
        metadata={"extractor_name": "clause_segmenter_v1", "clause_count": len(clauses)},
    )
    validate_inventory_evidence(document.text, inv, update_facts=True)
    return inv
