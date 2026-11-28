"""Deterministic numeric, currency, and percentage extraction with Indian/Western scales."""

from __future__ import annotations

import re

from factindic.schemas import NumericValue

_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

_HINDI_NUMBER_WORDS: dict[str, float] = {
    # Devanagari 1-10
    "एक": 1.0,
    "दो": 2.0,
    "तीन": 3.0,
    "चार": 4.0,
    "पांच": 5.0,
    "पाँच": 5.0,
    "छह": 6.0,
    "छः": 6.0,
    "सात": 7.0,
    "आठ": 8.0,
    "नौ": 9.0,
    "दस": 10.0,
    # Roman Hindi 1-10
    "ek": 1.0,
    "do": 2.0,
    "teen": 3.0,
    "chaar": 4.0,
    "char": 4.0,
    "paanch": 5.0,
    "panch": 5.0,
    "chhah": 6.0,
    "chhe": 6.0,
    "che": 6.0,
    "saat": 7.0,
    "sat": 7.0,
    "aath": 8.0,
    "ath": 8.0,
    "nau": 9.0,
    "das": 10.0,
}

# Avoid treating English auxiliary verb "do" as the Hindi number 2
_ENGLISH_DO_PREV_RE = re.compile(r"\b(?:to|will|can|could|should|would|may|might|did|must|i|you|we|they)\s+$", re.IGNORECASE)
_ENGLISH_DO_NEXT_RE = re.compile(r"^\s+(?:not|you|we|they|it|this|that|so|anything|something|nothing)\b", re.IGNORECASE)

_HINDI_WORD_PATTERN = re.compile(
    r"(?P<qualifier>(?:at\s+least|at\s+most|more\s+than|less\s+than|over|under|nearly|approx(?:imately)?|about|around|exactly|"
    r"कम\s+से\s+कम|अधिक\s+से\s+अधिक|लगभग|करीब|ठीक)\s+)?"
    r"(?:(?<=^)|(?<=[\s(\"'“‘]))"
    r"(?P<word>एक|दो|तीन|चार|पांच|पाँच|छह|छः|सात|आठ|नौ|दस|"
    r"ek|do|teen|chaar|char|paanch|panch|chhah|chhe|che|saat|sat|aath|ath|nau|das)"
    r"(?=$|[\s,.;:!?)\"'”’])"
    r"(?:\s*(?P<scale>crores?|cr|करोड़|करोड़|lakhs?|lac|लाख|thousand|हज़ार|हजार|millions?|billions?))?",
    re.IGNORECASE,
)

_SCALES: dict[str, tuple[str, float]] = {
    "crore": ("crore", 1e7),
    "crores": ("crore", 1e7),
    "cr": ("crore", 1e7),
    "करोड़": ("crore", 1e7),
    "करोड़": ("crore", 1e7),
    "lakh": ("lakh", 1e5),
    "lakhs": ("lakh", 1e5),
    "lac": ("lakh", 1e5),
    "लाख": ("lakh", 1e5),
    "thousand": ("thousand", 1e3),
    "हज़ार": ("thousand", 1e3),
    "हजार": ("thousand", 1e3),
    "million": ("million", 1e6),
    "millions": ("million", 1e6),
    "billion": ("billion", 1e9),
    "billions": ("billion", 1e9),
}

_NUMBER_PATTERN = re.compile(
    r"(?P<qualifier>(?:at\s+least|at\s+most|more\s+than|less\s+than|over|under|nearly|approx(?:imately)?|about|around|exactly|"
    r"कम\s+से\s+कम|अधिक\s+से\s+अधिक|लगभग|करीब|ठीक)\s+)?"
    r"(?P<currency_pre>₹|rs\.?|inr|\$|usd|eur|€)?\s*"
    r"(?P<num>[0-9०-९]+(?:,[0-9०-९]+)*(?:\.[0-9०-९]+)?)"
    r"(?:\s*(?P<scale>crores?|cr|करोड़|करोड़|lakhs?|lac|लाख|thousand|हज़ार|हजार|millions?|billions?))?"
    r"(?:\s*(?P<unit_post>percentage\s+points?|प्रतिशत\s+अंक|%|percent|प्रतिशत|रुपये|रुपए|rupees|inr|usd|dollars?))?",
    re.IGNORECASE,
)


def _normalize_qualifier(raw: str | None) -> str | None:
    if not raw:
        return None
    q = raw.strip().lower()
    if q in {"at least", "कम से कम"}:
        return "at_least"
    if q in {"at most", "अधिक से अधिक"}:
        return "at_most"
    if q in {"more than", "over"}:
        return "more_than"
    if q in {"less than", "under"}:
        return "less_than"
    if q in {"approx", "approximately", "about", "around", "nearly", "लगभग", "करीब"}:
        return "approx"
    if q in {"exactly", "ठीक"}:
        return "exact"
    return q


def _normalize_unit(currency_pre: str | None, unit_post: str | None) -> str | None:
    if unit_post:
        u = unit_post.strip().lower()
        if "percentage point" in u or "प्रतिशत अंक" in u:
            return "percentage_points"
        if u in {"%", "percent", "प्रतिशत"}:
            return "percent"
        if u in {"रुपये", "रुपए", "rupees", "inr"}:
            return "INR"
        if u in {"usd", "dollar", "dollars"}:
            return "USD"
    if currency_pre:
        c = currency_pre.strip().lower().rstrip(".")
        if c in {"₹", "rs", "inr"}:
            return "INR"
        if c in {"$", "usd"}:
            return "USD"
        if c in {"€", "eur"}:
            return "EUR"
    return None


_HTML_OR_SENTINEL_RE = re.compile(r"<extra_id_\d+>|<[A-Za-z/][^>]*>")


def extract_numbers(text: str) -> list[NumericValue]:
    """Extract structured NumericValue records while preserving original surface spans.

    T5 sentinel tokens (<extra_id_0>) and HTML/XML-like tags are masked with spaces
    of identical length so character offsets remain exact without extracting tag IDs.
    """
    masked_text = _HTML_OR_SENTINEL_RE.sub(lambda m: " " * len(m.group(0)), text)
    results: list[NumericValue] = []
    for match in _NUMBER_PATTERN.finditer(masked_text):
        raw_num = match.group("num")
        if not raw_num:
            continue
        ascii_num = raw_num.translate(_DEVANAGARI_DIGITS).replace(",", "")
        try:
            value = float(ascii_num)
        except ValueError:
            continue

        scale_raw = match.group("scale")
        scale_name: str | None = None
        multiplier = 1.0
        if scale_raw:
            scale_info = _SCALES.get(scale_raw.lower())
            if scale_info:
                scale_name, multiplier = scale_info

        unit = _normalize_unit(match.group("currency_pre"), match.group("unit_post"))
        qualifier = _normalize_qualifier(match.group("qualifier"))
        surface = match.group(0).strip()
        start = match.start() + (len(match.group(0)) - len(match.group(0).lstrip()))
        end = start + len(surface)

        results.append(
            NumericValue(
                value=value,
                scale=scale_name,
                unit=unit,
                normalized_value=value * multiplier,
                surface_form=surface,
                qualifier=qualifier,
                source_span=(start, end),
            )
        )

    occupied = [r.source_span for r in results]
    for match in _HINDI_WORD_PATTERN.finditer(masked_text):
        word_raw = match.group("word")
        value = _HINDI_NUMBER_WORDS.get(word_raw.lower())
        if value is None:
            continue

        surface = match.group(0).strip()
        start = match.start() + (len(match.group(0)) - len(match.group(0).lstrip()))
        end = start + len(surface)

        if any(not (end <= s or start >= e) for s, e in occupied):
            continue

        if word_raw.lower() == "do":
            w_start = match.start("word")
            w_end = match.end("word")
            if _ENGLISH_DO_PREV_RE.search(text[max(0, w_start - 20) : w_start]) or _ENGLISH_DO_NEXT_RE.search(
                text[w_end : min(len(text), w_end + 20)]
            ):
                continue

        scale_raw = match.group("scale")
        scale_name = None
        multiplier = 1.0
        if scale_raw:
            scale_info = _SCALES.get(scale_raw.lower())
            if scale_info:
                scale_name, multiplier = scale_info

        results.append(
            NumericValue(
                value=value,
                scale=scale_name,
                unit=None,
                normalized_value=value * multiplier,
                surface_form=surface,
                qualifier=_normalize_qualifier(match.group("qualifier")),
                source_span=(start, end),
            )
        )

    results.sort(key=lambda item: item.source_span[0])
    return results
