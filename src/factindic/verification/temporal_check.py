"""Deterministic temporal and modality consistency checks."""

from __future__ import annotations

from factindic.extraction.temporal import extract_temporal_expressions
from factindic.schemas import Modality


def check_temporal_consistency(
    claim_text: str,
    evidence_texts: list[str],
    *,
    reference_date: str | None = None,
) -> tuple[str, list[str]]:
    """Verify temporal expressions and modality against source evidence.

    Returns (status, reasons) where status is 'pass', 'conflict', 'ambiguous', or 'not_applicable'.
    """
    claim_temps = extract_temporal_expressions(claim_text, reference_date=reference_date)
    if not claim_temps:
        return "not_applicable", []

    evidence_temps = []
    for ev in evidence_texts:
        evidence_temps.extend(extract_temporal_expressions(ev, reference_date=reference_date))

    reasons: list[str] = []
    has_ambiguous = False
    has_unsupported = False

    for c_temp in claim_temps:
        if c_temp.resolution_status == "ambiguous":
            has_ambiguous = True
            reasons.append(
                f"Temporal expression {c_temp.surface_form!r} is ambiguous without context."
            )
            continue

        if not evidence_temps:
            has_unsupported = True
            reasons.append(
                f"Claim introduces temporal expression {c_temp.surface_form!r} not present in evidence."
            )
            continue

        # Check if claim turned an uncertain/possible time into a certain one
        matched = [
            e_temp
            for e_temp in evidence_temps
            if e_temp.surface_form.lower() == c_temp.surface_form.lower()
            or (
                c_temp.resolved_value is not None
                and e_temp.resolved_value == c_temp.resolved_value
            )
        ]
        if not matched:
            reasons.append(
                f"Temporal mismatch: claim has {c_temp.surface_form!r}, "
                f"evidence has {[e.surface_form for e in evidence_temps]}."
            )
            continue

        if c_temp.certainty == Modality.CERTAIN and any(
            e.certainty == Modality.POSSIBLE for e in matched
        ):
            reasons.append(
                f"Modality escalation: evidence expresses uncertainty around {c_temp.surface_form!r}, "
                "but claim states it as certain."
            )

    if any("mismatch" in r.lower() or "escalation" in r.lower() for r in reasons):
        return "conflict", reasons
    if has_unsupported:
        return "unsupported", reasons
    if has_ambiguous:
        return "ambiguous", reasons
    return "pass", []
