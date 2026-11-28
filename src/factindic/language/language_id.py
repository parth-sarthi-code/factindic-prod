"""Language identification distinguishing Hindi, English (incl. Indian English),
Devanagari code-mixing, Roman Hinglish, mixed-script, and ambiguous text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from factindic.language.script_id import detect_scripts
from factindic.schemas import LanguageCode, ScriptType

# Grammatical Romanized Hindi markers (copulas, auxiliaries, postpositions, pronouns, negation).
# Excludes Indian-English loanwords like "crore", "lakh", "rupee(s)" to avoid
# misclassifying Indian-English news articles as Roman Hinglish.
_ROMAN_HINDI_GRAMMAR_MARKERS = frozenset(
    {
        "hai",
        "hain",
        "tha",
        "thi",
        "the",
        "hoga",
        "hogi",
        "honge",
        "hua",
        "hui",
        "hue",
        "nahi",
        "nahin",
        "mat",
        "kya",
        "kyun",
        "kyunki",
        "kaise",
        "kab",
        "kahan",
        "kaun",
        "aur",
        "lekin",
        "magar",
        "bhi",
        "toh",
        "mein",
        "se",
        "ko",
        "ka",
        "ki",
        "ke",
        "ne",
        "pe",
        "tak",
        "liye",
        "saath",
        "baad",
        "pehle",
        "yeh",
        "woh",
        "iss",
        "uss",
        "hum",
        "aap",
        "tum",
        "karna",
        "karke",
        "kiya",
        "kiye",
        "karenge",
        "raha",
        "rahi",
        "rahe",
        "gaya",
        "gayi",
        "gaye",
        "diya",
        "liya",
        "aaj",
        "kal",
        "abhi",
        "nayi",
        "naya",
        "naye",
        "kar",
        "agle",
        "pichhle",
        "jiske",
        "jiski",
        "jisme",
        "jabki",
        "hisaab",
        "wajah",
        "karan",
    }
)

# Overlap with common English words ("the", "is", "me", "to", "par", "hi", "na")
_AMBIGUOUS_TOKENS = frozenset({"the", "is", "me", "to", "par", "hi", "na", "in", "on", "no"})

_ENGLISH_FUNCTION_WORDS = frozenset(
    {
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "have",
        "has",
        "had",
        "will",
        "would",
        "could",
        "should",
        "may",
        "might",
        "can",
        "this",
        "that",
        "these",
        "those",
        "with",
        "from",
        "into",
        "about",
        "after",
        "before",
        "between",
        "under",
        "over",
        "and",
        "but",
        "or",
        "for",
        "not",
        "of",
        "in",
        "on",
        "at",
        "to",
        "by",
        "as",
        "an",
        "which",
        "while",
        "their",
        "they",
        "there",
        "its",
        "said",
        "announced",
        "government",
        "policy",
        "project",
    }
)

_DEV_CHAR_RE = re.compile(r"[\u0900-\u097F]")
_LAT_CHAR_RE = re.compile(r"[A-Za-z]")
_LATIN_WORD_RE = re.compile(r"\b[a-zA-Z]+\b")


@dataclass
class LanguageDetectionResult:
    language: LanguageCode
    confidence: float
    is_code_mixed: bool = False
    evidence: dict[str, Any] = field(default_factory=dict)


def detect_language_with_evidence(text: str) -> LanguageDetectionResult:
    """Identify language with confidence and diagnostic lexical/script evidence."""
    if not text or not text.strip():
        return LanguageDetectionResult(
            language=LanguageCode.UNKNOWN,
            confidence=0.0,
            is_code_mixed=False,
            evidence={"reason": "empty_text"},
        )

    scripts = detect_scripts(text)
    has_dev = ScriptType.DEVANAGARI in scripts
    has_lat = ScriptType.LATIN in scripts
    dev_chars = len(_DEV_CHAR_RE.findall(text))
    lat_chars = len(_LAT_CHAR_RE.findall(text))
    latin_words = [tok.lower() for tok in _LATIN_WORD_RE.findall(text)]
    total_words = max(1, len(text.split()))

    if has_dev and has_lat:
        meaningful_lat = [w for w in latin_words if len(w) >= 2]
        dev_ratio = dev_chars / max(1, dev_chars + lat_chars)
        lat_word_ratio = len(meaningful_lat) / total_words
        ev = {
            "devanagari_chars": dev_chars,
            "latin_chars": lat_chars,
            "devanagari_ratio": round(dev_ratio, 4),
            "latin_words_count": len(meaningful_lat),
            "latin_word_ratio": round(lat_word_ratio, 4),
        }
        # Incidental Latin tokens/acronyms/entities in an overwhelmingly Devanagari text
        # should NOT be labeled as meaningful code-mixing.
        if dev_ratio >= 0.90 and (len(meaningful_lat) < 5 or lat_word_ratio < 0.05):
            ev["code_mixing_note"] = "incidental_latin_tokens_only"
            return LanguageDetectionResult(
                language=LanguageCode.HINDI,
                confidence=round(dev_ratio, 4),
                is_code_mixed=False,
                evidence=ev,
            )
        return LanguageDetectionResult(
            language=LanguageCode.HI_EN,
            confidence=0.92,
            is_code_mixed=True,
            evidence=ev,
        )

    if has_dev:
        return LanguageDetectionResult(
            language=LanguageCode.HINDI,
            confidence=0.98,
            is_code_mixed=False,
            evidence={"devanagari_chars": dev_chars, "latin_chars": 0},
        )

    if has_lat:
        if not latin_words:
            return LanguageDetectionResult(
                language=LanguageCode.UNKNOWN,
                confidence=0.0,
                evidence={"reason": "no_alpha_words"},
            )

        matched_hi = [
            tok
            for tok in latin_words
            if tok in _ROMAN_HINDI_GRAMMAR_MARKERS and tok not in _AMBIGUOUS_TOKENS
        ]
        matched_en = [tok for tok in latin_words if tok in _ENGLISH_FUNCTION_WORDS]

        hi_count = len(matched_hi)
        en_count = len(matched_en)
        total_markers = hi_count + en_count
        hi_ratio = hi_count / total_markers if total_markers > 0 else 0.0

        ev = {
            "total_latin_words": len(latin_words),
            "hindi_marker_count": hi_count,
            "english_marker_count": en_count,
            "hindi_marker_ratio": round(hi_ratio, 4),
            "matched_hindi_markers": sorted(set(matched_hi))[:15],
        }

        # Strong Roman Hinglish: multiple Hindi grammatical markers and meaningful ratio
        if hi_count >= 2 and (hi_ratio >= 0.25 or hi_count >= en_count):
            conf = round(min(0.98, 0.55 + 0.43 * hi_ratio), 4)
            return LanguageDetectionResult(
                language=LanguageCode.HI_EN,
                confidence=conf,
                is_code_mixed=True,
                evidence=ev,
            )

        # Borderline / ambiguous: >= 2 Hindi markers in a mostly English text, or 1 Hindi marker in a very short text with <= 1 English marker
        if (hi_count >= 2 and 0.12 <= hi_ratio < 0.25) or (
            hi_count == 1 and en_count <= 1 and len(latin_words) <= 6
        ):
            return LanguageDetectionResult(
                language=LanguageCode.AMBIGUOUS,
                confidence=0.5,
                is_code_mixed=False,
                evidence=ev,
            )

        # English (including Indian English with loanwords like crore/lakh)
        conf = round(min(0.98, 0.70 + 0.28 * (1.0 - hi_ratio)), 4)
        return LanguageDetectionResult(
            language=LanguageCode.ENGLISH,
            confidence=conf,
            is_code_mixed=False,
            evidence=ev,
        )

    return LanguageDetectionResult(
        language=LanguageCode.UNKNOWN,
        confidence=0.0,
        evidence={"reason": "non_latin_non_devanagari"},
    )


def detect_language(text: str) -> LanguageCode:
    """Identify document or segment language separately from script."""
    return detect_language_with_evidence(text).language
