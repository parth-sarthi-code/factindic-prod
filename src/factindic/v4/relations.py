"""Lightweight grounded dependency/relationship graph over normalized SourceFactV2 items."""

from __future__ import annotations

import re

from factindic.fact_inventory.schema import SourceFactV2
from factindic.language.normalization import normalize_text
from factindic.v4.schemas import ClauseUnit, FactRelation, RelationType

_TOKEN_RE = re.compile(r"[^\w\u0900-\u097f]+")
_EXPLICIT_CAUSE_RE = re.compile(
    r"\b(?:because|due\s+to|amid|whose\s+main\s+reason|therefore|isliye|kyunki|is\s+wajah\s+se|isi\s+wajah\s+se|जिसका\s+मुख्य\s+कारण|क्योंकि|इसलिए|वजह\s+से)\b",
    re.IGNORECASE,
)
_EXPLICIT_QUAL_RE = re.compile(
    r"\b(?:subject\s+to|depend\s+on|depends\s+on|depend\s+karegi|depend\s+karega|not\s+yet|already\s+implemented|"
    r"eligibility|registration\s+requirements|final\s+rules|terms|per\s+निर्भर|शर्तों|लागू\s+नहीं)\b",
    re.IGNORECASE,
)
_PROPOSAL_ANCHOR_RE = re.compile(r"\b(?:propos\w*|draft|framework|scheme|benefits|rules|policy|योजना|प्रस्तावित)\b", re.IGNORECASE)


def _tokens(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.split(normalize_text(text).lower()) if len(t) > 2}


def build_fact_relations(
    facts: list[SourceFactV2],
    clauses: list[ClauseUnit] | None = None,
    *,
    conflict_pairs: list[tuple[str, str]] | None = None,
) -> list[FactRelation]:
    """Construct conservative, evidence-backed FactRelation edges (never infer causation from adjacency)."""
    relations: list[FactRelation] = []
    seen: set[tuple[str, str, RelationType]] = set()

    clause_to_fact: dict[str, str] = {}
    for f in facts:
        cid = f.metadata.get("clause_id")
        if isinstance(cid, str):
            clause_to_fact[cid] = f.fact_id

    def _add(src_id: str, dst_id: str, rel_type: RelationType, ev: str, span: tuple[int, int] | None, conf: float, origin: str) -> None:
        if src_id == dst_id:
            return
        key = (src_id, dst_id, rel_type)
        if key in seen:
            return
        seen.add(key)
        relations.append(
            FactRelation(
                relation_id=f"rel_{len(relations) + 1:03d}",
                source_fact_id=src_id,
                target_fact_id=dst_id,
                relationship_type=rel_type,
                source_evidence=ev[:220],
                evidence_span=span,
                confidence=conf,
                origin=origin,
            )
        )

    def _span_of(f: SourceFactV2) -> tuple[int, int] | None:
        if not f.evidence_spans:
            return None
        return (f.evidence_spans[0].start_char, f.evidence_spans[0].end_char)

    def _surface(f: SourceFactV2) -> str:
        return (f.original_surface_forms[0] if f.original_surface_forms else f.normalized_representation) or ""

    # 1. Preserve verified conflict pairs cleanly as CONTRASTS edges
    fact_by_id = {f.fact_id: f for f in facts}
    for a_id, b_id in (conflict_pairs or []):
        fa, fb = fact_by_id.get(a_id), fact_by_id.get(b_id)
        if fa and fb:
            _add(a_id, b_id, RelationType.CONTRASTS, _surface(fb), _span_of(fb), 0.90, "conflict_pair")

    # 2. Structural intra-sentence clause dependencies
    for f in facts:
        surf = _surface(f)
        span = _span_of(f)
        c_parent = f.metadata.get("causal_parent")
        if isinstance(c_parent, str) and c_parent in clause_to_fact:
            rel = RelationType.CAUSES if _EXPLICIT_CAUSE_RE.search(surf) else RelationType.EXPLAINS
            _add(f.fact_id, clause_to_fact[c_parent], rel, surf, span, 0.88, "clause_structure")

        q_parent = f.metadata.get("qualification_parent")
        if isinstance(q_parent, str) and q_parent in clause_to_fact:
            ctype = f.metadata.get("clause_type")
            rel = RelationType.CONDITIONALLY_BOUNDS if ctype == "conditional" else RelationType.QUALIFIES
            _add(f.fact_id, clause_to_fact[q_parent], rel, surf, span, 0.86, "clause_structure")

        ctr_parent = f.metadata.get("contrast_parent")
        if isinstance(ctr_parent, str) and ctr_parent in clause_to_fact:
            _add(f.fact_id, clause_to_fact[ctr_parent], RelationType.CONTRASTS, surf, span, 0.84, "clause_structure")

        p_parent = f.metadata.get("parent_clause_id")
        if isinstance(p_parent, str) and p_parent in clause_to_fact:
            ctype = f.metadata.get("clause_type")
            if ctype == "temporal":
                _add(f.fact_id, clause_to_fact[p_parent], RelationType.TEMPORALLY_BOUNDS, surf, span, 0.84, "clause_structure")
            elif ctype == "concessive":
                _add(f.fact_id, clause_to_fact[p_parent], RelationType.CONTRASTS, surf, span, 0.80, "clause_structure")

    # 3. Cross-sentence discourse qualification, explicit cause, attribution & affect links
    for i, fi in enumerate(facts):
        si = _surface(fi)
        ti = _tokens(si)
        span_i = _span_of(fi)
        has_cause = bool(_EXPLICIT_CAUSE_RE.search(si))
        has_qual = bool(_EXPLICIT_QUAL_RE.search(si))
        has_prop = bool(_PROPOSAL_ANCHOR_RE.search(si))

        for j, fj in enumerate(facts):
            if i == j:
                continue
            sj = _surface(fj)
            tj = _tokens(sj)
            shared = ti & tj
            if not shared and not (fi.attribution and fi.attribution == fj.attribution):
                continue

            # Explicit qualification linking conditional/implementation status to a proposal
            if has_qual and _PROPOSAL_ANCHOR_RE.search(sj) and (len(shared) >= 2 or has_prop):
                if j < i:
                    _add(fi.fact_id, fj.fact_id, RelationType.QUALIFIES, si, span_i, 0.82, "discourse_connector")

            # Explicit causal connector linking explanation to outcome (only with explicit lexical marker!)
            if has_cause and len(shared) >= 2 and 0 < (i - j) <= 2:
                _add(fi.fact_id, fj.fact_id, RelationType.EXPLAINS, si, span_i, 0.78, "discourse_connector")

            # Shared attribution frame links claims from the same named source (direct successor only)
            if fi.attribution and fj.attribution and fi.attribution.lower() == fj.attribution.lower() and j == i + 1:
                _add(fi.fact_id, fj.fact_id, RelationType.ATTRIBUTES, sj, _span_of(fj), 0.75, "entity_shared")

            # Quantitative/temporal bounding when adjacent sibling facts share subject & temporal anchor
            if fi.temporal and not fj.temporal and len(shared) >= 2 and j == i + 1:
                _add(fi.fact_id, fj.fact_id, RelationType.TEMPORALLY_BOUNDS, si, span_i, 0.72, "entity_shared")

            # Affected population link (primary proposal/policy -> affected stakeholders/borrowers)
            if (
                re.search(r"\b(?:affect|impact|pad\s+sakta|borrowers|delivery\s+partners)\b", si, re.IGNORECASE)
                and not _EXPLICIT_CAUSE_RE.search(sj)
                and (_PROPOSAL_ANCHOR_RE.search(sj) or re.search(r"\b(?:rate\s+hike|repo\s+rate|borrowing\s+costs)\b", sj, re.IGNORECASE))
                and j < i
                and ("policy" in shared or "proposal" in shared or "borrowers" in ti or "costs" in shared or "partners" in ti)
            ):
                _add(fj.fact_id, fi.fact_id, RelationType.AFFECTS, si, span_i, 0.76, "discourse_connector")

    return relations
