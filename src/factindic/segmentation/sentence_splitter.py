"""Deterministic sentence splitter for Hindi, English, and code-mixed text.

Preserves exact [start_char, end_char) character offsets into the original text.
"""

from __future__ import annotations

import re

from factindic.language.language_id import detect_language
from factindic.language.normalization import normalize_text
from factindic.language.script_id import detect_scripts
from factindic.schemas import TextSegment

_ABBREVIATIONS = frozenset(
    {
        "mr",
        "mrs",
        "ms",
        "dr",
        "prof",
        "sr",
        "jr",
        "st",
        "rs",
        "no",
        "vs",
        "etc",
        "eg",
        "ie",
        "approx",
        "gov",
        "govt",
        "jan",
        "feb",
        "mar",
        "apr",
        "aug",
        "sep",
        "sept",
        "oct",
        "nov",
        "dec",
    }
)

_TERMINATORS = frozenset({".", "।", "!", "?"})
_CLOSING_QUOTES = frozenset({'"', "'", "”", "’", ")", "]"})
_WORD_BEFORE_DOT_RE = re.compile(r"([A-Za-z]+)\.$")


def _is_abbreviation(text: str, dot_index: int) -> bool:
    window = text[max(0, dot_index - 15) : dot_index + 1]
    match = _WORD_BEFORE_DOT_RE.search(window)
    if not match:
        return False
    token = match.group(1).lower()
    if token in _ABBREVIATIONS:
        return True
    # Single-letter initials like "A. P. J." or "U.S."
    if len(token) == 1:
        return True
    return False


def _is_decimal_point(text: str, dot_index: int) -> bool:
    return (
        dot_index > 0
        and dot_index + 1 < len(text)
        and text[dot_index - 1].isdigit()
        and text[dot_index + 1].isdigit()
    )


def split_sentences(text: str, id_prefix: str = "s") -> list[TextSegment]:
    """Split text into sentences with exact character offsets."""
    if not text or not text.strip():
        return []

    boundaries: list[tuple[int, int]] = []
    n = len(text)
    seg_start = 0

    # Advance seg_start past leading whitespace
    while seg_start < n and text[seg_start].isspace():
        seg_start += 1

    i = seg_start
    while i < n:
        ch = text[i]
        # Paragraph break on double newline
        if ch == "\n" and i + 1 < n and text[i + 1] == "\n":
            end = i
            while end > seg_start and text[end - 1].isspace():
                end -= 1
            if end > seg_start:
                boundaries.append((seg_start, end))
            i += 2
            while i < n and text[i].isspace():
                i += 1
            seg_start = i
            continue

        if ch in _TERMINATORS:
            if ch == "." and (_is_decimal_point(text, i) or _is_abbreviation(text, i)):
                i += 1
                continue

            end = i + 1
            while end < n and text[end] in _CLOSING_QUOTES:
                end += 1

            # Split if followed by end-of-text or whitespace
            if end == n or text[end].isspace():
                if end > seg_start:
                    boundaries.append((seg_start, end))
                i = end
                while i < n and text[i].isspace():
                    i += 1
                seg_start = i
                continue

        i += 1

    if seg_start < n:
        end = n
        while end > seg_start and text[end - 1].isspace():
            end -= 1
        if end > seg_start:
            boundaries.append((seg_start, end))

    segments: list[TextSegment] = []
    for idx, (start_char, end_char) in enumerate(boundaries, start=1):
        seg_text = text[start_char:end_char]
        segments.append(
            TextSegment(
                segment_id=f"{id_prefix}_{idx:03d}",
                text=seg_text,
                normalized_text=normalize_text(seg_text),
                start_char=start_char,
                end_char=end_char,
                language=detect_language(seg_text),
                scripts=detect_scripts(seg_text),
                segment_type="sentence",
            )
        )
    return segments
