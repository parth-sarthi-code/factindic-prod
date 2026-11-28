"""Postprocessing utilities for generated summaries."""

from __future__ import annotations

import re

_T5_SENTINEL_RE = re.compile(r"<extra_id_\d+>")
_MULTI_SPACE_RE = re.compile(r"\s+")


def clean_generated_summary(text: str) -> str:
    """Remove T5/mT5 sentinel tokens (<extra_id_N>) and normalize spacing."""
    cleaned = _T5_SENTINEL_RE.sub(" ", text)
    return _MULTI_SPACE_RE.sub(" ", cleaned).strip()
