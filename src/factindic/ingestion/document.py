"""Load source documents from raw text or JSONL pilot/dataset files."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from factindic.schemas import Document


def _stable_id(text: str, prefix: str = "doc") -> str:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{digest}"


def load_document_from_text(
    text: str,
    document_id: str | None = None,
    title: str | None = None,
    reference_date: str | None = None,
    source_dataset: str | None = None,
    split: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> Document:
    """Construct a Document without mutating the original text."""
    doc_id = document_id or _stable_id(text)
    return Document(
        document_id=doc_id,
        text=text,
        title=title,
        reference_date=reference_date,
        source_dataset=source_dataset,
        split=split,
        metadata=metadata or {},
    )


def load_jsonl_documents(
    path: str | Path,
    *,
    source_dataset: str | None = None,
    split: str | None = None,
    limit: int | None = None,
) -> list[Document]:
    """Load Document records from a JSONL file (e.g., XL-Sum or MUTANT pilots)."""
    file_path = Path(path)
    docs: list[Document] = []
    with file_path.open("r", encoding="utf-8") as handle:
        for idx, line in enumerate(handle):
            if limit is not None and idx >= limit:
                break
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            text = row.get("text", "")
            doc_id = str(row.get("id") or _stable_id(text))
            extra_meta = {
                k: v
                for k, v in row.items()
                if k not in {"id", "text", "title", "date", "reference_date"}
            }
            docs.append(
                Document(
                    document_id=doc_id,
                    text=text,
                    title=row.get("title"),
                    reference_date=row.get("reference_date") or row.get("date"),
                    source_dataset=source_dataset or row.get("dataset"),
                    split=split or row.get("split"),
                    metadata=extra_meta,
                )
            )
    return docs
