"""Utilities for verifying and slicing exact character offsets."""

from __future__ import annotations

from factindic.schemas import CharSpan


def slice_span(source: str, start_char: int, end_char: int) -> str:
    """Return the exact substring for [start_char, end_char), validating bounds."""
    if start_char < 0 or end_char < start_char or end_char > len(source):
        raise ValueError(
            f"Invalid span [{start_char}, {end_char}) for text of length {len(source)}"
        )
    return source[start_char:end_char]


def assert_valid_span(source: str, span: CharSpan) -> None:
    """Raise ValueError if a CharSpan does not match the exact slice in source."""
    actual = slice_span(source, span.start_char, span.end_char)
    if actual != span.text:
        raise ValueError(
            f"Span text mismatch at [{span.start_char}, {span.end_char}): "
            f"expected {span.text!r}, found {actual!r}"
        )


def find_exact_span(source: str, substring: str, start_from: int = 0) -> CharSpan | None:
    """Locate substring in source and return a verified CharSpan, or None."""
    if not substring:
        return None
    idx = source.find(substring, start_from)
    if idx < 0:
        return None
    return CharSpan(start_char=idx, end_char=idx + len(substring), text=substring)
