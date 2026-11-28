"""Stage G: Source coverage verification (separate from claim consistency)."""

from __future__ import annotations

import re

from factindic.language.normalization import normalize_text
from factindic.v4.schemas import CoveragePlan, CoverageReport

_TOKEN_RE = re.compile(r"[^\w\u0900-\u097f.]+")
_NUM_RE = re.compile(r"\d+(?:\.\d+)?")


def _tokens(text: str) -> set[str]:
    norm = normalize_text(text).lower()
    toks = {t.strip(".") for t in _TOKEN_RE.split(norm) if len(t.strip(".")) > 1}
    toks.update(_NUM_RE.findall(norm))
    return toks


def _numeric_preserved(surface_form: str, summary_text: str, sum_toks: set[str]) -> bool:
    nums = _NUM_RE.findall(normalize_text(surface_form))
    if nums:
        s_nums = set(_NUM_RE.findall(normalize_text(summary_text)))
        return all(n in s_nums for n in nums)
    ntoks = _tokens(surface_form)
    return bool(ntoks & sum_toks) if ntoks else True


def verify_coverage(plan: CoveragePlan, summary_text: str) -> CoverageReport:
    """Measure selected & critical source fact coverage independently of claim consistency."""
    sum_toks = _tokens(summary_text)
    selected = plan.selected_facts
    must_ids = set(plan.must_include_fact_ids)

    covered_ids: list[str] = []
    omissions: list[str] = []

    all_tracked = list(selected) + list(plan.unselected_facts)
    seen_ids = set()
    tracked_unique = []
    for rf in all_tracked:
        if rf.fact.fact_id not in seen_ids:
            seen_ids.add(rf.fact.fact_id)
            tracked_unique.append(rf)

    selected_covered = 0
    critical_total = 0
    critical_covered = 0
    quant_total = 0
    quant_preserved = 0
    attr_total = 0
    attr_preserved = 0

    for rf in tracked_unique:
        f = rf.fact
        f_text = f.normalized_representation or " ".join(f.original_surface_forms)
        f_toks = _tokens(f_text)
        overlap = (len(f_toks & sum_toks) / len(f_toks)) if f_toks else 0.0
        # Also verify key numeric tokens are retained if present
        num_ok = all(
            _numeric_preserved(q.surface_form, summary_text, sum_toks)
            for q in f.quantities
        ) if f.quantities else True
        is_covered = overlap >= 0.45 and num_ok

        if is_covered:
            covered_ids.append(f.fact_id)
            if rf.selected:
                selected_covered += 1
        elif rf.must_not_omit or rf.selected:
            desc = f.original_surface_forms[0][:80] if f.original_surface_forms else (f.subject or f.fact_id)
            omissions.append(f"{f.fact_id}: {desc}")

        if f.quantities:
            quant_total += 1
            if num_ok and (rf.selected or is_covered):
                quant_preserved += 1
        if f.attribution:
            attr_total += 1
            attr_toks = _tokens(f.attribution)
            if attr_toks and (attr_toks & sum_toks):
                attr_preserved += 1

        if f.fact_id in must_ids:
            critical_total += 1
            if is_covered:
                critical_covered += 1

    sel_cov = round(selected_covered / len(selected), 4) if selected else 0.0
    crit_cov = round(critical_covered / critical_total, 4) if critical_total else sel_cov
    quant_rate = round(quant_preserved / quant_total, 4) if quant_total else 1.0
    attr_rate = round(attr_preserved / attr_total, 4) if attr_total else 1.0
    src_comp = round(len(covered_ids) / len(tracked_unique), 4) if tracked_unique else 0.0
    over_compressed = (critical_total > 0 and crit_cov < 0.5) or (len(selected) >= 2 and sel_cov < 0.5)

    return CoverageReport(
        document_id=plan.document_id,
        critical_fact_coverage=crit_cov,
        selected_fact_coverage=sel_cov,
        quantitative_preservation_rate=quant_rate,
        attribution_preservation_rate=attr_rate,
        source_completeness_ratio=src_comp,
        covered_fact_ids=covered_ids,
        important_omissions=omissions,
        potential_over_compression=over_compressed,
    )
