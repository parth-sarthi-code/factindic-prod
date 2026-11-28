"""Phase I Evaluation: Audit-aware proposition categorization and summary quality metrics."""

from __future__ import annotations

from collections import Counter
from typing import Any

from factindic.fact_inventory.schema import SourceFactInventory, ValidationStatus
from factindic.language.language_id import detect_language
from factindic.language.normalization import normalize_text
from factindic.language.script_id import detect_scripts
from factindic.schemas import Polarity, ScriptType
from factindic.v4.schemas import FactIndicV4Result, V4ClaimStatus


def _span_iou(a0: int, a1: int, b0: int, b1: int) -> float:
    inter = max(0, min(a1, b1) - max(a0, b0))
    if inter == 0:
        return 0.0
    union = max(a1, b1) - min(a0, b0)
    return inter / union if union > 0 else 0.0


def audit_inventory_against_seed(
    records: list[dict[str, Any]],
    pred_by_doc: dict[str, SourceFactInventory],
) -> dict[str, Any]:
    """Classify predicted facts into 4 explicit audit buckets without penalizing unannotated facts as errors."""
    counts: Counter[str] = Counter()
    total_refs = 0
    matched_refs_total = 0

    for rec in records:
        did = rec["document_id"]
        refs = rec.get("human_gold_facts") or rec.get("seed_reference_facts") or []
        total_refs += len(refs)
        inv = pred_by_doc.get(did)
        if inv is None:
            continue

        matched_ref_idxs: set[int] = set()
        for pf in inv.facts:
            if pf.validation_status != ValidationStatus.VALID or not pf.evidence_spans:
                counts["demonstrably_unsupported"] += 1
                continue

            best_idx = None
            best_ov = 0.0
            for r_idx, rf in enumerate(refs):
                if r_idx in matched_ref_idxs:
                    continue
                for p_sp in pf.evidence_spans:
                    for r_sp in rf.get("evidence_spans", []):
                        ov = _span_iou(
                            p_sp.start_char, p_sp.end_char, r_sp["start_char"], r_sp["end_char"]
                        )
                        if ov > best_ov:
                            best_ov = ov
                            best_idx = r_idx

            if best_idx is not None and best_ov >= 0.25:
                rf = refs[best_idx]
                matched_ref_idxs.add(best_idx)
                r_pol = rf.get("polarity")
                if (
                    r_pol
                    and pf.polarity != Polarity.UNKNOWN
                    and r_pol != "unknown"
                    and pf.polarity.value != r_pol
                ):
                    counts["contradicted"] += 1
                else:
                    counts["matched_reference"] += 1
                    matched_refs_total += 1
            else:
                counts["unannotated_pending_review"] += 1

    total_pred = sum(counts.values())
    return {
        "total_predicted_facts": total_pred,
        "total_reference_facts": total_refs,
        "matched_reference_recall": round(matched_refs_total / total_refs, 4) if total_refs else 0.0,
        "categories": {
            "matched_reference": counts["matched_reference"],
            "unannotated_pending_review": counts["unannotated_pending_review"],
            "demonstrably_unsupported": counts["demonstrably_unsupported"],
            "contradicted": counts["contradicted"],
        },
        "annotation_scope_note": (
            "Seed benchmark contains prominent reference facts only; valid source-grounded "
            "propositions outside seed spans are placed in `unannotated_pending_review` rather than counted false."
        ),
    }


def _language_preserved(category: str, summary_text: str) -> bool:
    if not summary_text.strip():
        return False
    lang = detect_language(summary_text)
    scripts = set(detect_scripts(summary_text))
    if category == "hi":
        return ScriptType.DEVANAGARI in scripts and lang.value in {"hi", "hi_en"}
    if category == "en":
        return lang.value == "en"
    if category == "devanagari_hinglish":
        return ScriptType.DEVANAGARI in scripts
    if category == "roman_hinglish":
        return ScriptType.LATIN in scripts and ScriptType.DEVANAGARI not in scripts
    return True


def evaluate_v4_summary_quality(
    rows: list[tuple[str, str, FactIndicV4Result]],
) -> dict[str, Any]:
    """Compute end-to-end summary quality metrics across (category, source_text, result) tuples."""
    if not rows:
        return {}

    total_claims = 0
    unsupported_claims = 0
    contradicted_claims = 0
    supported_or_partial = 0
    crit_covs: list[float] = []
    omission_docs = 0
    num_fid: list[float] = []
    attr_fid: list[float] = []
    comp_ratios: list[float] = []
    lang_ok = 0
    valid_ev_rates: list[float] = []

    for cat, src_text, res in rows:
        ver = res.revision_outcome.final_verification
        final_text = res.revision_outcome.final_text
        for cr in ver.claim_results:
            total_claims += 1
            if cr.status in {V4ClaimStatus.UNSUPPORTED, V4ClaimStatus.UNCERTAIN}:
                unsupported_claims += 1
            elif cr.status == V4ClaimStatus.CONTRADICTED:
                contradicted_claims += 1
            else:
                supported_or_partial += 1

        fc = res.final_coverage
        crit_covs.append(fc.critical_fact_coverage)
        if fc.important_omissions:
            omission_docs += 1
        num_fid.append(fc.quantitative_preservation_rate)
        attr_fid.append(fc.attribution_preservation_rate)

        if src_text.strip():
            comp_ratios.append(len(final_text) / len(src_text))
        if _language_preserved(cat, final_text):
            lang_ok += 1

        facts = res.normalized_inventory.facts
        if facts:
            valid_ev_rates.append(
                sum(1 for f in facts if f.validation_status == ValidationStatus.VALID) / len(facts)
            )
        else:
            valid_ev_rates.append(0.0)

    n = len(rows)
    return {
        "documents": n,
        "total_final_claims": total_claims,
        "unsupported_proposition_rate": round(unsupported_claims / total_claims, 4) if total_claims else 0.0,
        "contradicted_proposition_rate": round(contradicted_claims / total_claims, 4) if total_claims else 0.0,
        "supported_or_partial_claim_rate": round(supported_or_partial / total_claims, 4) if total_claims else 0.0,
        "critical_fact_recall": round(sum(crit_covs) / n, 4),
        "important_omission_doc_rate": round(omission_docs / n, 4),
        "evidence_validity_rate": round(sum(valid_ev_rates) / n, 4),
        "numerical_fidelity": round(sum(num_fid) / n, 4),
        "attribution_fidelity": round(sum(attr_fid) / n, 4),
        "mean_compression_ratio": round(sum(comp_ratios) / len(comp_ratios), 4) if comp_ratios else 0.0,
        "language_preservation_rate": round(lang_ok / n, 4),
    }
