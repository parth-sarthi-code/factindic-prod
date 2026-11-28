"""Stage C: Conservative fact normalization and deduplication preserving conflicts."""

from __future__ import annotations

import re

from factindic.fact_inventory.schema import SourceFactInventory, SourceFactV2, ValidationStatus
from factindic.language.normalization import normalize_text
from factindic.schemas import Polarity
from factindic.v4.schemas import NormalizedFactInventory

_TOKEN_RE = re.compile(r"[^\w\u0900-\u097f]+")


def _content_tokens(text: str) -> set[str]:
    norm = normalize_text(text).lower()
    return {t for t in _TOKEN_RE.split(norm) if len(t) > 1}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _quantities_signature(fact: SourceFactV2) -> tuple[tuple[float, str | None], ...]:
    return tuple(sorted((q.normalized_value, q.unit) for q in fact.quantities))


def _temporal_signature(fact: SourceFactV2) -> tuple[str, ...]:
    return tuple(sorted((t.resolved_value or t.surface_form).lower() for t in fact.temporal))


def _span_iou(a: SourceFactV2, b: SourceFactV2) -> float:
    if not a.evidence_spans or not b.evidence_spans:
        return 0.0
    a0 = min(s.start_char for s in a.evidence_spans)
    a1 = max(s.end_char for s in a.evidence_spans)
    b0 = min(s.start_char for s in b.evidence_spans)
    b1 = max(s.end_char for s in b.evidence_spans)
    inter = max(0, min(a1, b1) - max(a0, b0))
    union = max(a1, b1) - min(a0, b0)
    return inter / union if union > 0 else 0.0


def _is_degenerate_fact(fact: SourceFactV2) -> bool:
    return not any(
        [
            fact.subject,
            fact.predicate,
            fact.object,
            fact.quantities,
            fact.temporal,
            fact.attribution,
        ]
    )


def _is_compatible_for_merge(a: SourceFactV2, b: SourceFactV2) -> bool:
    """Only merge near-duplicates when polarity, modality, attribution, numbers, dates match."""
    if a.polarity != b.polarity:
        return False
    if a.modality != b.modality:
        return False
    if (a.attribution or "").lower() != (b.attribution or "").lower():
        return False
    if _quantities_signature(a) != _quantities_signature(b):
        return False
    if _temporal_signature(a) != _temporal_signature(b):
        return False
    toks_a = _content_tokens(a.normalized_representation or " ".join(a.original_surface_forms))
    toks_b = _content_tokens(b.normalized_representation or " ".join(b.original_surface_forms))
    if _jaccard(toks_a, toks_b) >= 0.72:
        return True
    # Merge same-span redundant re-statements or qualifier splits from identical source span
    if _span_iou(a, b) >= 0.85:
        if not toks_a or not toks_b:
            return True
        inter = len(toks_a & toks_b)
        min_len = min(len(toks_a), len(toks_b))
        if min_len > 0 and (inter / min_len >= 0.65 or _jaccard(toks_a, toks_b) >= 0.45):
            return True
    return False


def _are_contradictory(a: SourceFactV2, b: SourceFactV2) -> bool:
    """Detect candidate contradictory source facts on shared topic/entities."""
    toks_a = _content_tokens(a.normalized_representation or " ".join(a.original_surface_forms))
    toks_b = _content_tokens(b.normalized_representation or " ".join(b.original_surface_forms))
    if _jaccard(toks_a, toks_b) < 0.35:
        return False
    if (
        a.polarity != Polarity.UNKNOWN
        and b.polarity != Polarity.UNKNOWN
        and a.polarity != b.polarity
    ):
        return True
    qa, qb = _quantities_signature(a), _quantities_signature(b)
    if qa and qb and qa != qb:
        return True
    return False


def normalize_and_deduplicate(inventory: SourceFactInventory) -> NormalizedFactInventory:
    """Normalize representations, merge only evidence-compatible duplicates, preserve conflicts."""
    kept: list[SourceFactV2] = []
    merged_groups: list[list[str]] = []

    for fact in inventory.facts:
        if _is_degenerate_fact(fact):
            continue
        surface = " ".join(fact.original_surface_forms).strip()
        norm_text = fact.normalized_representation or (normalize_text(surface) if surface else None)
        norm_fact = fact.model_copy(update={"normalized_representation": norm_text})

        # Never merge unverified/invalid facts into verified ones silently
        matched_idx: int | None = None
        for idx, existing in enumerate(kept):
            if (
                existing.validation_status == ValidationStatus.VALID
                and norm_fact.validation_status == ValidationStatus.VALID
                and _is_compatible_for_merge(existing, norm_fact)
            ):
                matched_idx = idx
                break

        if matched_idx is None:
            kept.append(norm_fact)
            merged_groups.append([norm_fact.fact_id])
        else:
            target = kept[matched_idx]
            # Merge spans & surface forms conservatively
            seen_spans = {(s.start_char, s.end_char) for s in target.evidence_spans}
            merged_spans = list(target.evidence_spans)
            for sp in norm_fact.evidence_spans:
                if (sp.start_char, sp.end_char) not in seen_spans:
                    merged_spans.append(sp)
                    seen_spans.add((sp.start_char, sp.end_char))

            merged_surfaces = list(dict.fromkeys([*target.original_surface_forms, *norm_fact.original_surface_forms]))
            merged_sids = list(dict.fromkeys([*target.source_sentence_ids, *norm_fact.source_sentence_ids]))
            # Prefer richer SPO slots when one side is None
            kept[matched_idx] = target.model_copy(
                update={
                    "subject": target.subject or norm_fact.subject,
                    "predicate": target.predicate or norm_fact.predicate,
                    "object": target.object or norm_fact.object,
                    "qualifiers": list(dict.fromkeys([*target.qualifiers, *norm_fact.qualifiers])),
                    "original_surface_forms": merged_surfaces,
                    "evidence_spans": merged_spans,
                    "source_sentence_ids": merged_sids,
                    "confidence": max(target.confidence or 0.0, norm_fact.confidence or 0.0) or None,
                }
            )
            merged_groups[matched_idx].append(norm_fact.fact_id)

    conflict_pairs: list[tuple[str, str]] = []
    for i in range(len(kept)):
        for j in range(i + 1, len(kept)):
            if _are_contradictory(kept[i], kept[j]):
                conflict_pairs.append((kept[i].fact_id, kept[j].fact_id))
                kept[i].metadata["has_source_conflict"] = True
                kept[j].metadata["has_source_conflict"] = True

    return NormalizedFactInventory(
        document_id=inventory.document_id,
        facts=kept,
        merged_duplicate_groups=[g for g in merged_groups if len(g) > 1],
        conflict_pairs=conflict_pairs,
        original_fact_count=len(inventory.facts),
        deduplicated_fact_count=len(kept),
        completeness_status=inventory.completeness_status,
        completeness_reasons=list(inventory.completeness_reasons),
    )
