"""Language, script identification, and non-destructive normalization."""

from factindic.language.language_id import detect_language
from factindic.language.normalization import normalize_text
from factindic.language.script_id import detect_scripts

__all__ = ["detect_language", "detect_scripts", "normalize_text"]
