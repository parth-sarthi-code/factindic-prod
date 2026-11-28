"""Fine-grained language and script dominance classification (Section 6)."""

from __future__ import annotations

import re
from typing import Any, Literal

from factindic.language.language_id import (
    LanguageDetectionResult,
    detect_language_with_evidence,
)
from factindic.schemas import LanguageCode

FineScriptClass = Literal[
    "devanagari",
    "latin",
    "devanagari_dominant",
    "roman_dominant",
    "mixed_script",
    "other",
]

_DEV_CHAR_RE = re.compile(r"[\u0900-\u097F]")
_LAT_CHAR_RE = re.compile(r"[A-Za-z]")


def classify_language_and_script_with_evidence(
    text: str,
) -> tuple[LanguageCode, FineScriptClass, LanguageDetectionResult]:
    """Classify text into (LanguageCode, FineScriptClass, LanguageDetectionResult)."""
    det = detect_language_with_evidence(text)
    if not text or not text.strip():
        return LanguageCode.UNKNOWN, "other", det

    dev_chars = len(_DEV_CHAR_RE.findall(text))
    lat_chars = len(_LAT_CHAR_RE.findall(text))
    total_alpha = dev_chars + lat_chars
    if total_alpha == 0:
        return LanguageCode.UNKNOWN, "other", det

    if dev_chars > 0 and lat_chars == 0:
        return det.language, "devanagari", det

    if lat_chars > 0 and dev_chars == 0:
        if det.language == LanguageCode.HI_EN:
            return LanguageCode.HI_EN, "roman_dominant", det
        return det.language, "latin", det

    dev_ratio = dev_chars / total_alpha
    if det.language == LanguageCode.HINDI:
        return LanguageCode.HINDI, "devanagari", det
    if dev_ratio >= 0.70:
        return det.language, "devanagari_dominant", det
    if dev_ratio <= 0.30:
        return det.language, "roman_dominant", det
    return det.language, "mixed_script", det


def classify_language_and_script(text: str) -> tuple[LanguageCode, FineScriptClass]:
    """Classify text into (LanguageCode, FineScriptClass) without mutating text."""
    lang, script, _ = classify_language_and_script_with_evidence(text)
    return lang, script
