"""Common interface for Source Fact Inventory extractors."""

from __future__ import annotations

from typing import Protocol

from factindic.fact_inventory.schema import SourceFactInventory
from factindic.schemas import Document


class SourceFactExtractor(Protocol):
    """Protocol implemented by all Stage 3 source fact extractors."""

    name: str

    def extract(self, document: Document) -> SourceFactInventory:
        """Extract an evidence-linked `SourceFactInventory` from an immutable `Document`."""
        ...
