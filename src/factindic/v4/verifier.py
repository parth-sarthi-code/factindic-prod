"""Stage F: Proposition-level verification against SourceFactInventory & source text."""

from __future__ import annotations

import re
from collections import Counter

from factindic.evidence.alignment import align_claims
from factindic.fact_inventory.deterministic_extractor import _detect_polarity
from factindic.fact_inventory.schema import SourceFactV2, ValidationStatus
from factindic.language.normalization import normalize_text
from factindic.schemas import DecisionState, EvidenceBundle, Modality, Polarity, SummaryClaim
from factindic.segmentation.claim_extractor import extract_claims
from factindic.verification.decision_engine import DecisionEngine
from factindic.verification.numeric_check import check_numeric_consistency
from factindic.verification.temporal_check import check_temporal_consistency
from factindic.verification.verifier_base import ClaimVerifier
from factindic.v4.schemas import (
    ClaimVerificationRecord,
    IngestedDocument,
    NormalizedFactInventory,
    V4ClaimStatus,
    VerificationSummaryReport,
)

_TOKEN_RE = re.compile(r"[^\w\u0900-\u097f]+")
_CAP_ENTITY_RE = re.compile(r"\b[A-Z][A-Za-z0-9\-]{2,}\b")
_CAUSAL_RE = re.compile(
    r"\b(?:because|due to|caused|therefore|led to|as a result|क्योंकि|के कारण|वजह से|इसलिए|जिससे|kyunki|isliye|wajah se)\b",
    re.IGNORECASE,
)
_UNIT_RE = re.compile(
    r"(%|percent|percentage|crores?|lakhs?|millions?|billions?|rupees?|inr|usd|dollars?|km|kg|mw|gw|करोड़|लाख|हजार|रुपये|रुपए|प्रतिशत)",
    re.IGNORECASE,
)
_STOP_CAPS = {
    "The",
    "This",
    "That",
    "These",
    "Those",
    "According",
    "Possibly",
    "Shayad",
    "However",
    "Meanwhile",
    "Earlier",
    "After",
    "Before",
    "In",
    "On",
    "At",
    "By",
    "For",
}


def _tokens(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.split(normalize_text(text).lower()) if len(t) > 1}


def _jaccard_and_containment(claim_toks: set[str], fact_toks: set[str]) -> tuple[float, float]:
    if not claim_toks or not fact_toks:
        return 0.0, 0.0
    inter = len(claim_toks & fact_toks)
    return inter / len(claim_toks | fact_toks), inter / len(claim_toks)


def _match_source_facts(
    claim_text: str,
    facts: list[SourceFactV2],
    *,
    top_k: int = 3,
) -> list[tuple[SourceFactV2, float, float]]:
    c_toks = _tokens(claim_text)
    scored = []
    for f in facts:
        if f.validation_status == ValidationStatus.INVALID:
            continue
        f_text = f.normalized_representation or " ".join(f.original_surface_forms)
        jacc, cont = _jaccard_and_containment(c_toks, _tokens(f_text))
        if cont >= 0.25 or jacc >= 0.20:
            scored.append((f, cont, jacc))
    scored.sort(key=lambda x: (-x[1], -x[2]))
    return scored[:top_k]


def _check_entities_against_source(claim_text: str, evidence_pool: str) -> tuple[bool, list[str]]:
    ev_lower = normalize_text(evidence_pool).lower()
    missing = []
    for m in _CAP_ENTITY_RE.finditer(claim_text):
        ent = m.group(0)
        if ent in _STOP_CAPS:
            continue
        if ent.lower() not in ev_lower:
            missing.append(ent)
    return len(missing) == 0, missing


class FactIndicV4Verifier:
    """Verifies summary propositions against Stage C inventory and Stage A segments."""

    def __init__(self, *, claim_verifier: ClaimVerifier | None = None) -> None:
        self.decision_engine = DecisionEngine(verifier=claim_verifier) if claim_verifier else None

    def verify(
        self,
        summary_text: str,
        ingested: IngestedDocument,
        normalized_inventory: NormalizedFactInventory,
    ) -> VerificationSummaryReport:
        claims = extract_claims(summary_text)
        bundles = align_claims(claims, ingested.document.segments, top_k=3, min_score=0.08)

        records: list[ClaimVerificationRecord] = []
        for claim, bundle in zip(claims, bundles):
            rec = self._verify_single_claim(claim, bundle, ingested, normalized_inventory)
            records.append(rec)

        counts = dict(Counter(r.status.value for r in records))
        return VerificationSummaryReport(
            document_id=ingested.document.document_id,
            summary_text=summary_text,
            claim_results=records,
            status_counts=counts,
        )

    def _verify_single_claim(
        self,
        claim: SummaryClaim,
        bundle: EvidenceBundle,
        ingested: IngestedDocument,
        normalized_inventory: NormalizedFactInventory,
    ) -> ClaimVerificationRecord:
        matched = _match_source_facts(claim.text, normalized_inventory.facts)
        matched_facts = [m[0] for m in matched]
        matched_ids = [f.fact_id for f in matched_facts]

        ev_texts: list[str] = []
        for f in matched_facts:
            for sp in f.evidence_spans:
                if sp.text not in ev_texts:
                    ev_texts.append(sp.text)
        for sp in bundle.evidence:
            if sp.text not in ev_texts:
                ev_texts.append(sp.text)

        reasons: list[str] = []
        if not ev_texts:
            return ClaimVerificationRecord(
                claim_id=claim.claim_id,
                claim_text=claim.text,
                start_char=claim.start_char,
                end_char=claim.end_char,
                status=V4ClaimStatus.UNSUPPORTED,
                reasons=["no_supporting_source_facts_or_evidence"],
            )

        # 1. Numeric & temporal deterministic checks
        num_status, num_reasons = check_numeric_consistency(claim.text, ev_texts)
        temp_status, temp_reasons = check_temporal_consistency(
            claim.text, ev_texts, reference_date=ingested.document.reference_date
        )
        reasons.extend(num_reasons)
        reasons.extend(temp_reasons)

        # 2. Entity & SPO consistency
        pool_text = " ".join(ev_texts)
        ent_ok, missing_ents = _check_entities_against_source(claim.text, pool_text)
        if not ent_ok:
            reasons.append(f"ungrounded_entities:{','.join(missing_ents)}")

        c_toks = _tokens(claim.text)
        best_cont = matched[0][1] if matched else 0.0
        pool_toks = _tokens(pool_text)
        pool_cont = len(c_toks & pool_toks) / len(c_toks) if c_toks else 0.0
        max_cont = max(best_cont, pool_cont)
        spo_ok = max_cont >= 0.45 and ent_ok
        if not spo_ok:
            reasons.append(f"low_proposition_grounding:containment={max_cont:.2f}")

        # 3. Polarity, modality, and attribution consistency against top matched SourceFact
        claim_pol = _detect_polarity(claim.text)
        pol_ok = True
        mod_ok = True
        attr_ok = True
        if matched_facts:
            top_f = matched_facts[0]
            if (
                top_f.polarity != Polarity.UNKNOWN
                and claim_pol != Polarity.UNKNOWN
                and not any(
                    f.polarity == claim_pol or f.polarity == Polarity.UNKNOWN
                    for f in matched_facts
                )
            ):
                pol_ok = False
                reasons.append(f"polarity_conflict:claim={claim_pol.value}_vs_source={top_f.polarity.value}")

            if top_f.modality in {Modality.POSSIBLE, Modality.CONDITIONAL} and not any(
                w in claim.text.lower()
                for w in (
                    "may",
                    "might",
                    "could",
                    "possibly",
                    "perhaps",
                    "potentially",
                    "likely",
                    "propose",
                    "proposed",
                    "proposal",
                    "draft",
                    "depend",
                    "depends",
                    "depending",
                    "dependent",
                    "subject to",
                    "risk",
                    "risks",
                    "if",
                    "conditional",
                    "शायद",
                    "संभव",
                    "संभावित",
                    "प्रस्तावित",
                    "प्रस्ताव",
                    "मसौदा",
                    "निर्भर",
                    "जोखिम",
                    "सकता",
                    "सकती",
                    "सकते",
                    "अगर",
                    "यदि",
                    "shayad",
                    "sakta",
                    "sakti",
                    "sakte",
                    "nirbhar",
                    "agar",
                )
            ):
                mod_ok = False
                reasons.append("uncertainty_modality_omitted")

            if top_f.attribution:
                attr_norm = normalize_text(top_f.attribution).lower()
                claim_norm = normalize_text(claim.text).lower()
                attr_toks = _tokens(top_f.attribution)
                if attr_norm not in claim_norm and not (attr_toks and (attr_toks & c_toks)):
                    attr_ok = False
                    reasons.append(f"missing_attribution:{top_f.attribution}")

        # Optional neural verifier signal (never overrides deterministic failures to SUPPORTED)
        nli_decision: DecisionState | None = None
        if self.decision_engine is not None and bundle.evidence:
            v_res = self.decision_engine.verify_claim(
                claim, bundle, reference_date=ingested.document.reference_date
            )
            nli_decision = v_res.decision
            reasons.extend(v_res.reasons)

        # Unit & causal relation consistency checks
        claim_units = {m.group(0).lower() for m in _UNIT_RE.finditer(normalize_text(claim.text))}
        pool_units = {m.group(0).lower() for m in _UNIT_RE.finditer(normalize_text(pool_text))}
        unit_ok = True
        if claim_units and pool_units and not claim_units.issubset(pool_units):
            # Allow simple singular/plural or common symbol equivalence (% vs percent)
            def _norm_u(u: str) -> str:
                return {"%": "percent", "percentage": "percent", "प्रतिशत": "percent"}.get(u, u.rstrip("s"))
            if not ({_norm_u(u) for u in claim_units}.issubset({_norm_u(u) for u in pool_units})):
                unit_ok = False
                reasons.append(f"unit_mismatch:claim={sorted(claim_units)}_vs_source={sorted(pool_units)}")

        causal_ok = True
        if _CAUSAL_RE.search(claim.text) and not _CAUSAL_RE.search(pool_text):
            causal_ok = False
            reasons.append("ungrounded_causal_relation")

        trace_links = [
            {
                "fact_id": f.fact_id,
                "span_ids": [sp.segment_id or "" for sp in f.evidence_spans],
                "spans": [[sp.start_char, sp.end_char] for sp in f.evidence_spans],
                "evidence_quotes": [sp.text for sp in f.evidence_spans],
            }
            for f in matched_facts
        ]

        # Exact verbatim substring in source document or retrieved evidence spans
        claim_norm_cmp = normalize_text(claim.text).lower().rstrip(".।?! ")
        src_doc_norm = normalize_text(ingested.document.text).lower()
        verbatim_in_source = bool(
            len(claim_norm_cmp) >= 12
            and (
                claim_norm_cmp in src_doc_norm
                or any(claim_norm_cmp in normalize_text(ev).lower() for ev in ev_texts)
            )
        )

        # Conservative status resolution hierarchy
        if (
            num_status == "conflict"
            or temp_status == "conflict"
            or not pol_ok
            or not unit_ok
            or nli_decision == DecisionState.CONTRADICTED
        ):
            status = V4ClaimStatus.CONTRADICTED
        elif not ent_ok and max_cont < 0.35:
            status = V4ClaimStatus.UNSUPPORTED
        elif num_status == "unsupported" or temp_status == "unsupported":
            status = V4ClaimStatus.UNSUPPORTED
        elif max_cont < 0.30:
            status = V4ClaimStatus.UNSUPPORTED
        elif (
            (nli_decision == DecisionState.UNCERTAIN and not verbatim_in_source and max_cont < 0.78)
            or temp_status == "ambiguous"
            or not causal_ok
        ):
            status = V4ClaimStatus.UNCERTAIN
        elif not attr_ok or not mod_ok or not ent_ok or max_cont < 0.65:
            status = V4ClaimStatus.PARTIALLY_SUPPORTED
        else:
            status = V4ClaimStatus.SUPPORTED

        return ClaimVerificationRecord(
            claim_id=claim.claim_id,
            claim_text=claim.text,
            start_char=claim.start_char,
            end_char=claim.end_char,
            status=status,
            matched_fact_ids=matched_ids,
            supporting_evidence_texts=ev_texts[:3],
            entity_consistent=ent_ok,
            spo_consistent=spo_ok,
            polarity_consistent=pol_ok,
            modality_consistent=mod_ok,
            numeric_status=num_status,
            temporal_status=temp_status,
            unit_consistent=unit_ok,
            causal_consistent=causal_ok,
            attribution_consistent=attr_ok,
            trace_links=trace_links,
            reasons=list(dict.fromkeys(reasons)),
        )
