"""Temporal expression extraction preserving surface form, type, and ambiguity."""

from __future__ import annotations

import re

from factindic.schemas import Modality, TemporalExpression

_MONTHS = (
    "january|february|march|april|may|june|july|august|september|october|november|december|"
    "jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec|"
    "जनवरी|फरवरी|मार्च|अप्रैल|मई|जून|जुलाई|अगस्त|सितंबर|अक्टूबर|नवंबर|दिसंबर"
)

_ABS_DATE_RE = re.compile(
    rf"\b(?:\d{{4}}-\d{{2}}-\d{{2}}|\d{{1,2}}\s+(?:{_MONTHS})\s+\d{{4}}|(?:{_MONTHS})\s+\d{{1,2}},?\s+\d{{4}})\b",
    re.IGNORECASE,
)

_YEAR_OR_MONTH_RE = re.compile(
    rf"\b(?:{_MONTHS})(?:\s+\d{{4}})?\b|\b(?:19|20)\d{{2}}\b",
    re.IGNORECASE,
)

_RELATIVE_RE = re.compile(
    r"\b(?:today|tomorrow|yesterday|next\s+(?:year|month|week|monday|tuesday|wednesday|thursday|friday|saturday|sunday)|"
    r"last\s+(?:year|month|week|monday|tuesday|wednesday|thursday|friday|saturday|sunday)|"
    r"this\s+(?:year|month|week)|"
    r"aaj|kal|parso|agle\s+(?:saal|mahine|hafte)|pichhle\s+(?:saal|mahine|hafte))\b|"
    r"आज|कल|परसों|अगले\s+(?:वर्ष|साल|महीने|हफ्ते|सप्ताह)|पिछले\s+(?:वर्ष|साल|महीने|हफ्ते|सप्ताह)|दो\s+दिन\s+बाद",
    re.IGNORECASE,
)

_DURATION_RE = re.compile(
    r"\b(?:for\s+)?(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
    r"(?:days?|weeks?|months?|years?|hours?|minutes?)\b|"
    r"(?:\d+|एक|दो|तीन|चार|पांच|छह|सात|आठ|नौ|दस)\s+(?:दिन|दिनों|हफ्ते|सप्ताह|महीने|महीनों|साल|वर्ष)",
    re.IGNORECASE,
)

_UNCERTAIN_MODIFIER_RE = re.compile(
    r"\b(?:around|possibly|probably|expected|may|might|approx(?:imately)?|shayad)\b|शायद|लगभग|संभव",
    re.IGNORECASE,
)


def _resolve_relative(surface: str, reference_date: str | None) -> tuple[str | None, str]:
    low = surface.strip().lower()
    if low in {"kal", "कल"}:
        return None, "ambiguous"
    if not reference_date:
        return None, "unresolved"
    # Simple year resolution for next/last/this year when reference_date is YYYY-MM-DD
    if len(reference_date) >= 4 and reference_date[:4].isdigit():
        ref_year = int(reference_date[:4])
        if low in {"next year", "agle saal", "अगले वर्ष", "अगले साल"}:
            return str(ref_year + 1), "resolved"
        if low in {"last year", "pichhle saal", "पिछले वर्ष", "पिछले साल"}:
            return str(ref_year - 1), "resolved"
        if low in {"this year"}:
            return str(ref_year), "resolved"
        if low in {"today", "aaj", "आज"}:
            return reference_date, "resolved"
    return None, "unresolved"


def extract_temporal_expressions(
    text: str,
    *,
    reference_date: str | None = None,
) -> list[TemporalExpression]:
    """Extract temporal expressions without overwriting original spans or guessing dates."""
    found: list[TemporalExpression] = []
    occupied_spans: list[tuple[int, int]] = []

    def _overlaps(start: int, end: int) -> bool:
        return any(not (end <= s or start >= e) for s, e in occupied_spans)

    def _certainty_near(start: int) -> Modality:
        window = text[max(0, start - 25) : start]
        if _UNCERTAIN_MODIFIER_RE.search(window):
            return Modality.POSSIBLE
        return Modality.CERTAIN

    for match in _ABS_DATE_RE.finditer(text):
        s, e = match.start(), match.end()
        surface = match.group(0).strip()
        occupied_spans.append((s, e))
        found.append(
            TemporalExpression(
                surface_form=surface,
                normalized_time=surface,
                time_type="absolute",
                reference_date=reference_date,
                resolved_value=surface,
                resolution_status="resolved",
                certainty=_certainty_near(s),
                source_span=(s, e),
            )
        )

    for match in _RELATIVE_RE.finditer(text):
        s, e = match.start(), match.end()
        if _overlaps(s, e):
            continue
        surface = match.group(0).strip()
        occupied_spans.append((s, e))
        resolved, status = _resolve_relative(surface, reference_date)
        found.append(
            TemporalExpression(
                surface_form=surface,
                normalized_time=None,
                time_type="relative",
                reference_date=reference_date,
                resolved_value=resolved,
                resolution_status=status,
                certainty=_certainty_near(s),
                source_span=(s, e),
            )
        )

    for match in _DURATION_RE.finditer(text):
        s, e = match.start(), match.end()
        if _overlaps(s, e):
            continue
        surface = match.group(0).strip()
        occupied_spans.append((s, e))
        found.append(
            TemporalExpression(
                surface_form=surface,
                normalized_time=None,
                time_type="duration",
                reference_date=reference_date,
                resolved_value=None,
                resolution_status="resolved",
                certainty=_certainty_near(s),
                source_span=(s, e),
            )
        )

    for match in _YEAR_OR_MONTH_RE.finditer(text):
        s, e = match.start(), match.end()
        if _overlaps(s, e):
            continue
        surface = match.group(0).strip()
        if not surface:
            continue
        # Never treat lowercase English modal verb "may" (without a year) as the month of May.
        if surface.lower() == "may" and not re.search(r"\d{4}", surface) and surface[0].islower():
            continue
        occupied_spans.append((s, e))
        found.append(
            TemporalExpression(
                surface_form=surface,
                normalized_time=surface,
                time_type="absolute",
                reference_date=reference_date,
                resolved_value=surface,
                resolution_status="resolved",
                certainty=_certainty_near(s),
                source_span=(s, e),
            )
        )

    found.sort(key=lambda item: item.source_span[0])
    return found
