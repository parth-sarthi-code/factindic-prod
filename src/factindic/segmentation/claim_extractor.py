"""Clause-aware atomic claim extractor preserving attribution, polarity, and modality."""

from __future__ import annotations

import re

from factindic.schemas import LanguageCode, Modality, Polarity, SummaryClaim, TextSegment
from factindic.segmentation.sentence_splitter import split_sentences

_NEGATION_RE = re.compile(
    r"\b(?:not|never|no|none|neither|nor|without|cannot|can't|didn't|doesn't|don't|"
    r"won't|wasn't|weren't|isn't|aren't|nahi|nahin|mat)\b|नहीं|न|मत",
    re.IGNORECASE,
)

_MODALITY_PATTERNS: list[tuple[re.Pattern[str], Modality]] = [
    (
        re.compile(
            r"\b(?:may|might|could|possibly|perhaps|likely|unlikely|shayad)\b|शायद|संभव|सकता|सकती|सकते",
            re.IGNORECASE,
        ),
        Modality.POSSIBLE,
    ),
    (
        re.compile(r"\b(?:expected|projected|anticipated|estimated)\b|उम्मीद|अनुमान", re.IGNORECASE),
        Modality.EXPECTED,
    ),
    (
        re.compile(r"\b(?:if|unless|provided that)\b|अगर|यदि", re.IGNORECASE),
        Modality.CONDITIONAL,
    ),
]

_ATTRIBUTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(
        r"^(.{2,60}?)\s+\b(?:said|stated|announced|claimed|reported|added|noted|told\s+reporters)\b(?:\s+that)?\s+(.+)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(.{2,60}?)\s+(?:ने\s+कहा|ने\s+बताया|ने\s+घोषणा\s+की)\s*(?:कि)?\s*(.+)$",
    ),
]

# Conservative clause conjunctions: only split when both sides have >= 3 words
# and the sentence is not a single reporting clause that would lose attribution.
_CLAUSE_SPLIT_RE = re.compile(r"\s+(?:and|while|whereas|और|तथा|जबकि)\s+|;\s+", re.IGNORECASE)
_EN_PREDICATE_CUE_RE = re.compile(
    r"\b(?:is|am|are|was|were|be|been|has|have|had|do|does|did|will|would|shall|should|"
    r"can|could|may|might|must|said|held|kept|cut|fell|rose|led|made|took|gave|set|"
    r"remained|maintained|projected|expected|noted|added|announced|reported|proposed|"
    r"approved|resigned|linked|warned|indicated|stated|argued|[a-z]{3,}ed)\b",
    re.IGNORECASE,
)
_DEVA_PREDICATE_CUE_RE = re.compile(
    r"(?:^|[\s,(])(?:है|हैं|था|थी|थे|होगा|होगी|होंगे|किया|किए|गया|गई|गए|"
    r"रहा|रही|रहे|रहता|रहते|सकता|सकती|सकते|चाहिए|हुआ|हुई|हुए|"
    r"रखा|रखी|रखे|बताया|कहा|जताया|माना|निर्भर|प्रस्तावित|"
    r"रहेगा|रहेगी|रखेंगी|करेगा|करेगी|करेंगे)(?=$|[\s,।.)])"
)
_ROMAN_PREDICATE_CUE_RE = re.compile(
    r"\b(?:hai|hain|tha|thi|the|hoga|hogi|honge|kiya|kiye|hua|hui|hue|"
    r"raha|rahi|rahe|sakta|sakti|sakte|chahiye|karega|karegi|karenge|"
    r"milta|milti|milte|rakha|rakhi|rakhe|bola|kaha|bataya|depend)\b",
    re.IGNORECASE,
)


def _has_predicate_cue(fragment: str) -> bool:
    """Return True if fragment looks like a clausal segment rather than a bare NP item."""
    return bool(
        _EN_PREDICATE_CUE_RE.search(fragment)
        or _DEVA_PREDICATE_CUE_RE.search(fragment)
        or _ROMAN_PREDICATE_CUE_RE.search(fragment)
    )


def _detect_polarity(text: str) -> Polarity:
    return Polarity.NEGATIVE if _NEGATION_RE.search(text) else Polarity.POSITIVE


def _detect_modality(text: str) -> Modality:
    for pattern, modality in _MODALITY_PATTERNS:
        if pattern.search(text):
            return modality
    return Modality.CERTAIN


def _detect_attribution(text: str) -> str | None:
    for pattern in _ATTRIBUTION_PATTERNS:
        match = pattern.match(text.strip())
        if match:
            return match.group(1).strip()
    return None


def _split_clauses_preserving_offsets(sentence: TextSegment) -> list[tuple[str, int, int]]:
    """Split a sentence into conservative clauses while preserving exact offsets."""
    text = sentence.text
    # If the sentence has an explicit attribution prefix, keep it intact or propagate attribution
    if _detect_attribution(text) is not None:
        return [(text, sentence.start_char, sentence.end_char)]

    parts: list[tuple[str, int, int]] = []
    last = 0
    for match in _CLAUSE_SPLIT_RE.finditer(text):
        left = text[last : match.start()].strip()
        right = text[match.end() :].strip()
        sep = match.group(0).strip().lower()
        if sep in {"and", "और", "तथा"}:
            left_local = re.split(r"[,;:]", left)[-1].strip()
            right_local = re.split(r"[,;:]", right)[0].strip()
            if sep == "and" and re.match(
                r"^(?:(?:also|then|further|simultaneously|potentially|subsequently)\s+)?"
                r"(?:increased|increase|decreased|decrease|revised|revise|changed|change|"
                r"reduced|reduce|raised|raise|warned|noted|added|cut|fell|rose|kept|held|made|led|said|[a-z]{3,}ed)\b",
                right_local,
            ):
                continue
            if not (_has_predicate_cue(left_local) and _has_predicate_cue(right_local)):
                continue
        if len(left.split()) >= 3 and len(right.split()) >= 3:
            # Find exact left span
            l_start = text.find(left, last)
            parts.append((left, sentence.start_char + l_start, sentence.start_char + l_start + len(left)))
            last = match.end()

    tail = text[last:].strip()
    if tail:
        t_start = text.find(tail, last)
        parts.append((tail, sentence.start_char + t_start, sentence.start_char + t_start + len(tail)))

    return parts if parts else [(text, sentence.start_char, sentence.end_char)]


def extract_claims(
    text: str,
    *,
    sentences: list[TextSegment] | None = None,
    id_prefix: str = "c",
) -> list[SummaryClaim]:
    """Decompose text (typically a summary) into atomic SummaryClaim records."""
    sent_list = sentences if sentences is not None else split_sentences(text)
    claims: list[SummaryClaim] = []
    counter = 0

    for sent in sent_list:
        attribution = _detect_attribution(sent.text)
        clauses = _split_clauses_preserving_offsets(sent)
        for clause_text, start_char, end_char in clauses:
            counter += 1
            modality = _detect_modality(clause_text)
            if attribution and modality == Modality.CERTAIN:
                # Reported speech without stronger modal still carries attribution
                pass
            claims.append(
                SummaryClaim(
                    claim_id=f"{id_prefix}_{counter:03d}",
                    text=clause_text,
                    source_sentence_id=sent.segment_id,
                    start_char=start_char,
                    end_char=end_char,
                    polarity=_detect_polarity(clause_text),
                    modality=modality,
                    attribution=attribution,
                    language=sent.language if sent.language != LanguageCode.UNKNOWN else LanguageCode.UNKNOWN,
                )
            )
    return claims
