"""Source and claim extraction modules (numbers, temporal expressions, etc.)."""

from factindic.extraction.numbers import extract_numbers
from factindic.extraction.temporal import extract_temporal_expressions

__all__ = ["extract_numbers", "extract_temporal_expressions"]
