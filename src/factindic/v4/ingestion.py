"""Stage A: Source ingestion with immutable text, SHA-256 hash, language/script, and offsets."""

from __future__ import annotations

import hashlib

from factindic.ingestion.document import load_document_from_text
from factindic.language.language_id import detect_language_with_evidence
from factindic.language.script_id import detect_scripts
from factindic.schemas import Document
from factindic.segmentation.sentence_splitter import split_sentences
from factindic.v4.schemas import IngestedDocument


def ingest_source(
    text_or_doc: str | Document,
    *,
    document_id: str | None = None,
    reference_date: str | None = None,
) -> IngestedDocument:
    """Ingest raw text or an existing Document without mutating source text."""
    if isinstance(text_or_doc, Document):
        base_doc = text_or_doc
    else:
        base_doc = load_document_from_text(
            text_or_doc,
            document_id=document_id,
            reference_date=reference_date,
        )

    source_hash = hashlib.sha256(base_doc.text.encode("utf-8")).hexdigest()
    lang_res = detect_language_with_evidence(base_doc.text)
    scripts = detect_scripts(base_doc.text)
    segments = base_doc.segments or split_sentences(base_doc.text, id_prefix="s")

    prepared = base_doc.model_copy(
        update={
            "language": lang_res.language,
            "scripts": scripts,
            "segments": segments,
        }
    )
    return IngestedDocument(
        document=prepared,
        source_hash=source_hash,
        language=lang_res.language,
        language_confidence=lang_res.confidence,
        language_evidence=lang_res.evidence,
        scripts=scripts,
    )
