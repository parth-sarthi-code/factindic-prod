"""Script detection (Devanagari, Latin, Mixed) for segments and documents."""

from __future__ import annotations

import re

from factindic.schemas import ScriptType

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_LATIN_RE = re.compile(r"[A-Za-z]")


def detect_scripts(text: str) -> list[ScriptType]:
    """Return the scripts present in text in deterministic order."""
    has_devanagari = bool(_DEVANAGARI_RE.search(text))
    has_latin = bool(_LATIN_RE.search(text))

    scripts: list[ScriptType] = []
    if has_latin:
        scripts.append(ScriptType.LATIN)
    if has_devanagari:
        scripts.append(ScriptType.DEVANAGARI)
    if not scripts and text.strip():
        scripts.append(ScriptType.OTHER)
    return scripts
