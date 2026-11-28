"""Stage H: Bounded, conservative summary revision with mandatory reverification."""

from __future__ import annotations

from factindic.fact_inventory.schema import SourceFactV2, ValidationStatus
from factindic.v4.schemas import (
    IngestedDocument,
    NormalizedFactInventory,
    RevisionOutcome,
    RevisionStep,
    V4ClaimStatus,
    VerificationSummaryReport,
)
from factindic.v4.verifier import FactIndicV4Verifier


def _fact_surface(fact: SourceFactV2) -> str:
    if fact.original_surface_forms:
        return fact.original_surface_forms[0].strip()
    parts = [p for p in (fact.subject, fact.predicate, fact.object) if p]
    return " ".join(parts).strip()


def revise_summary_conservatively(
    draft_text: str,
    initial_verification: VerificationSummaryReport,
    ingested: IngestedDocument,
    normalized_inventory: NormalizedFactInventory,
    verifier: FactIndicV4Verifier,
    *,
    max_attempts: int = 2,
) -> RevisionOutcome:
    """Conservatively revise unsupported/contradicted/uncertain claims within a fixed budget."""
    fact_by_id = {f.fact_id: f for f in normalized_inventory.facts}
    current_text = draft_text
    current_ver = initial_verification
    steps: list[RevisionStep] = []

    def _needs_revision(ver: VerificationSummaryReport) -> bool:
        return any(
            c.status != V4ClaimStatus.SUPPORTED
            for c in ver.claim_results
        )

    for attempt in range(1, max(0, max_attempts) + 1):
        if not current_ver.claim_results or not _needs_revision(current_ver):
            break

        before = current_text
        new_sentences: list[str] = []
        used_repair_fids: set[str] = set()
        actions: list[str] = []

        for claim_rec in current_ver.claim_results:
            if claim_rec.status == V4ClaimStatus.SUPPORTED:
                # Skip partial fragment if its full parent repair fact is already emitted
                if any(claim_rec.claim_text in s for s in new_sentences):
                    continue
                if claim_rec.claim_text not in new_sentences:
                    new_sentences.append(claim_rec.claim_text)
                actions.append(f"{claim_rec.claim_id}:kept_supported")
                continue

            # Collect valid matched source facts in source order (for single or multi-fact repair)
            valid_repairs: list[SourceFactV2] = []
            for fid in claim_rec.matched_fact_ids:
                cand = fact_by_id.get(fid)
                if cand is not None and cand.validation_status == ValidationStatus.VALID:
                    valid_repairs.append(cand)
            valid_repairs.sort(
                key=lambda f: f.evidence_spans[0].start_char if f.evidence_spans else 10**9
            )
            repair_fact: SourceFactV2 | None = valid_repairs[0] if valid_repairs else None

            if claim_rec.status in {V4ClaimStatus.CONTRADICTED, V4ClaimStatus.PARTIALLY_SUPPORTED, V4ClaimStatus.UNCERTAIN} and repair_fact is not None:
                surf = _fact_surface(repair_fact)
                if (
                    claim_rec.status in {V4ClaimStatus.PARTIALLY_SUPPORTED, V4ClaimStatus.UNCERTAIN}
                    and surf
                    and surf.strip() in claim_rec.claim_text.strip()
                    and len(claim_rec.claim_text.strip()) > len(surf.strip()) + 5
                    and not any(
                        "contradicted" in (r or "").lower() or "entity" in (r or "").lower()
                        for r in (claim_rec.reasons if hasattr(claim_rec, "reasons") else [claim_rec.reason])
                    )
                ):
                    repaired = claim_rec.claim_text.strip()
                    reason_text = " ".join(claim_rec.reasons or []).lower()
                    if "attribution_omitted" in reason_text and repair_fact.attribution:
                        attr = repair_fact.attribution.strip()
                        if attr.lower() not in repaired.lower():
                            if any("\u0900" <= ch <= "\u097f" for ch in repaired):
                                repaired = f"{attr} के अनुसार, {repaired}"
                            elif any(w in repaired.lower() for w in (" hai", " ke ", " ki ", " mein ")):
                                repaired = f"{attr} ke mutabik, {repaired}"
                            else:
                                repaired = f"According to {attr}, {repaired}"
                    if "uncertainty_modality_omitted" in reason_text:
                        if any("\u0900" <= ch <= "\u097f" for ch in repaired):
                            repaired = f"संभावित रूप से {repaired}"
                        elif any(w in repaired.lower() for w in (" hai", " ke ", " ki ", " mein ")):
                            repaired = f"Shayad {repaired}"
                        else:
                            repaired = f"Possibly {repaired}"
                    if repaired not in new_sentences:
                        new_sentences.append(repaired)
                    used_repair_fids.add(repair_fact.fact_id)
                    actions.append(f"{claim_rec.claim_id}:repaired_multiclause_via_{repair_fact.fact_id}")
                    continue
                if (
                    claim_rec.status == V4ClaimStatus.CONTRADICTED
                    and surf.strip() == claim_rec.claim_text.strip()
                ):
                    actions.append(f"{claim_rec.claim_id}:dropped_unrepairable_contradiction")
                    continue

                # Emit up to 2 distinct valid repair facts (so multi-fact claims don't lose sibling numbers like 5.2%)
                emitted_any = False
                for rf in valid_repairs[:2]:
                    rsurf = _fact_surface(rf)
                    if not rsurf:
                        continue
                    # Strip orphan leading lowercase conjunction when emitted standalone
                    if rsurf.lower().startswith("and "):
                        rsurf = rsurf[4:].strip()
                        if rsurf and rsurf[0].islower():
                            if rf.subject:
                                rsurf = f"{rf.subject} {rsurf}"
                            else:
                                rsurf = rsurf[0].upper() + rsurf[1:]
                    if rf.fact_id in used_repair_fids or any(rsurf in s for s in new_sentences):
                        continue
                    cleaned_prev: list[str] = []
                    surf_low = rsurf.lower()
                    for s in new_sentences:
                        if s in rsurf:
                            continue
                        s_words = s.split()
                        trimmed = s
                        for cut in range(min(len(s_words), 12), 2, -1):
                            tail = " ".join(s_words[-cut:]).lower().strip(",; ")
                            if tail and surf_low.startswith(tail):
                                trimmed = " ".join(s_words[:-cut]).rstrip(",; ")
                                break
                        if trimmed:
                            cleaned_prev.append(trimmed)
                    new_sentences = cleaned_prev
                    new_sentences.append(rsurf)
                    used_repair_fids.add(rf.fact_id)
                    emitted_any = True

                if not emitted_any:
                    actions.append(f"{claim_rec.claim_id}:dedup_via_{repair_fact.fact_id}")
                    continue
                tag = "corrected_from" if claim_rec.status == V4ClaimStatus.CONTRADICTED else "grounded_partial_via"
                actions.append(f"{claim_rec.claim_id}:{tag}_{repair_fact.fact_id}")
            else:
                # Conservative drop for unsupported / uncertain / unrepairable contradictions
                actions.append(f"{claim_rec.claim_id}:dropped_{claim_rec.status.value}")

        normalized_sents: list[str] = []
        for idx_s, s in enumerate(new_sentences):
            st = s.strip()
            if not st:
                continue
            if st[-1] in ",;":
                nxt = new_sentences[idx_s + 1].strip() if idx_s + 1 < len(new_sentences) else ""
                if not nxt or nxt[0].isupper() or any("\u0900" <= ch <= "\u097f" for ch in st):
                    st = st[:-1].rstrip() + ("।" if any("\u0900" <= ch <= "\u097f" for ch in st) else ".")
            elif st[-1] not in ".।?!":
                nxt = new_sentences[idx_s + 1].strip() if idx_s + 1 < len(new_sentences) else ""
                if not nxt or nxt[0].isupper() or any("\u0900" <= ch <= "\u097f" for ch in st):
                    st = st + ("।" if any("\u0900" <= ch <= "\u097f" for ch in st) else ".")
            normalized_sents.append(st)
        candidate_text = " ".join(normalized_sents).strip()
        if candidate_text == before and attempt > 1:
            break

        reverified = verifier.verify(candidate_text, ingested, normalized_inventory)
        steps.append(
            RevisionStep(
                attempt=attempt,
                before_text=before,
                after_text=candidate_text,
                actions=actions,
                reverified_status_counts=reverified.status_counts,
            )
        )
        current_text = candidate_text
        current_ver = reverified

    exhausted = bool(_needs_revision(current_ver)) and len(steps) >= max_attempts
    return RevisionOutcome(
        document_id=ingested.document.document_id,
        original_text=draft_text,
        final_text=current_text,
        revision_count=len(steps),
        steps=steps,
        final_verification=current_ver,
        exhausted_budget=exhausted,
    )
