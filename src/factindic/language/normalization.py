"""Non-destructive secondary text normalization.

Never mutates or replaces the original source text; produces a secondary
normalized representation for matching and retrieval.
"""

from __future__ import annotations

import re
import unicodedata

_WHITESPACE_RE = re.compile(r"\s+")
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")


def normalize_text(text: str) -> str:
    """Return a Unicode-NFC, whitespace-normalized secondary string."""
    cleaned = unicodedata.normalize("NFC", text)
    cleaned = _ZERO_WIDTH_RE.sub("", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned
