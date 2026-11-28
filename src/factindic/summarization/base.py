"""Base summarizer protocol and deterministic JSON response cache."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Protocol

from factindic.schemas import Document, Summary


class Summarizer(Protocol):
    """Protocol for summary generators (Groq API, local models, or test doubles)."""

    def summarize(self, document: Document) -> Summary:
        ...


class SummaryCache:
    """File-backed cache keyed by (document text, model_id, prompt_version)."""

    def __init__(self, cache_dir: str | Path = ".cache/factindic") -> None:
        self.cache_dir = Path(cache_dir)

    def _key_path(self, text: str, model_id: str, prompt_version: str) -> Path:
        raw = f"{model_id}|{prompt_version}|{text}".encode("utf-8")
        digest = hashlib.sha256(raw).hexdigest()
        return self.cache_dir / f"{digest}.json"

    def get(self, text: str, model_id: str, prompt_version: str) -> Summary | None:
        path = self._key_path(text, model_id, prompt_version)
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        data["cached"] = True
        return Summary.model_validate(data)

    def put(self, text: str, summary: Summary) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path = self._key_path(
            text,
            summary.model_id or "unknown",
            summary.prompt_version or "v1",
        )
        path.write_text(summary.model_dump_json(indent=2), encoding="utf-8")
