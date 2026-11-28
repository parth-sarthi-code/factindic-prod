"""Deterministic numeric and unit consistency verification."""

from __future__ import annotations

import math

from factindic.extraction.numbers import extract_numbers
from factindic.schemas import NumericValue


def _units_compatible(a: NumericValue, b: NumericValue) -> bool:
    if a.unit is None or b.unit is None:
        return True
    return a.unit == b.unit


def _qualifiers_compatible(claim_num: NumericValue, src_num: NumericValue) -> bool:
    # "at_least 10" vs "exact 10" is a semantic conflict
    if claim_num.qualifier and src_num.qualifier and claim_num.qualifier != src_num.qualifier:
        return False
    if (claim_num.qualifier == "exact" and src_num.qualifier in {"at_least", "at_most", "approx"}) or (
        src_num.qualifier == "exact" and claim_num.qualifier in {"at_least", "at_most", "approx"}
    ):
        return False
    return True


def check_numeric_consistency(
    claim_text: str,
    evidence_texts: list[str],
) -> tuple[str, list[str]]:
    """Compare numbers in claim against numbers in evidence.

    Returns (status, reasons) where status is 'pass', 'conflict', or 'not_applicable'.
    """
    claim_nums = extract_numbers(claim_text)
    if not claim_nums:
        return "not_applicable", []

    evidence_nums: list[NumericValue] = []
    for ev in evidence_texts:
        evidence_nums.extend(extract_numbers(ev))

    if not evidence_nums:
        return "unsupported", ["Claim contains numeric value(s) not found in evidence."]

    reasons: list[str] = []
    for c_num in claim_nums:
        # Look for a matching normalized value
        value_matches = [
            e_num
            for e_num in evidence_nums
            if math.isclose(c_num.normalized_value, e_num.normalized_value, rel_tol=1e-4)
        ]
        if not value_matches:
            reasons.append(
                f"Numeric value mismatch: claim has {c_num.surface_form!r} "
                f"(normalized={c_num.normalized_value:g}), not matched in evidence."
            )
            continue

        unit_matches = [e_num for e_num in value_matches if _units_compatible(c_num, e_num)]
        if not unit_matches:
            reasons.append(
                f"Unit mismatch for {c_num.surface_form!r}: claim unit={c_num.unit!r} "
                f"conflicts with evidence unit(s)={[e.unit for e in value_matches]}."
            )
            continue

        qual_matches = [e_num for e_num in unit_matches if _qualifiers_compatible(c_num, e_num)]
        if not qual_matches:
            reasons.append(
                f"Qualifier mismatch for {c_num.surface_form!r}: claim qualifier={c_num.qualifier!r} "
                f"conflicts with evidence."
            )

    if reasons:
        return "conflict", reasons
    return "pass", []
