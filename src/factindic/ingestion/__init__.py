"""Document ingestion and character-offset preservation utilities."""

from factindic.ingestion.document import load_document_from_text, load_jsonl_documents
from factindic.ingestion.offsets import assert_valid_span, find_exact_span, slice_span

__all__ = [
    "assert_valid_span",
    "find_exact_span",
    "load_document_from_text",
    "load_jsonl_documents",
    "slice_span",
]
