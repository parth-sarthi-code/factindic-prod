"""Stage D: Clause- & Qualification-Aware Salience Ranking and Coverage Planning."""

from __future__ import annotations

from collections import Counter
import re

from factindic.fact_inventory.schema import SourceFactV2, ValidationStatus
from factindic.language.normalization import normalize_text
from factindic.schemas import Modality
from factindic.v4.schemas import (
    ClauseUnit,
    CoveragePlan,
    FactRelation,
    NormalizedFactInventory,
    RankedFact,
    RelationType,
)

_CAUSAL_RE = re.compile(
    r"\b(?:because|due to|caused|therefore|led to|as a result|since|amid|whose\s+main\s+reason|क्योंकि|के कारण|वजह से|इसलिए|जिससे|जिसका\s+मुख्य\s+कारण|परिणामस्वरूप|असर|kyunki|isliye|is\s+wajah\s+se|isi\s+wajah\s+se)\b",
    re.IGNORECASE,
)
_QUAL_RE = re.compile(
    r"\b(?:propos\w*|draft|not\s+yet|already\s+implemented.*nahi|subject\s+to|will\s+depend|depend\s+kareg\w*|eligibility|registration\s+requirements|final\s+rules|uncertain|potentially|प्रस्तावित|शर्तों|पर\s+निर्भर|लागू\s+नहीं)\b",
    re.IGNORECASE,
)
_STAKEHOLDER_RE = re.compile(
    r"\b(?:RBI|MPC|Monetary\s+Policy\s+Committee|Government|central\s+bank|delivery\s+partners|gig\s+workers|"
    r"workers|borrowers|consumers|customers|users|banks|lenders|regulators|platforms|"
    r"home\s+loans|personal\s+loans|automobile\s+loans|खाद्य|ईंधन|विनिर्माण|सेवा|आरबीआई|रिज़र्व\s+बैंक|सरकार|बैंक|उपभोक्ता|ग्राहक|कर्मचारी)\b|"
    r"\b[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})+\b",
    re.IGNORECASE,
)
_DECISION_MAKER_RE = re.compile(
    r"\b(?:decision\s+was\s+taken\s+by|monetary\s+policy\s+committee|\bmpc\b|voted\s+unanimously)\b",
    re.IGNORECASE,
)
_RANGE_OR_THRESHOLD_RE = re.compile(
    r"(?:\bfrom\s+\d+(?:\.\d+)?%?\s+to\s+\d+(?:\.\d+)?%?|basis\s+points|90\s*(?:days?|din|दिन))",
    re.IGNORECASE,
)
_TOPIC_TOK_RE = re.compile(r"[^\w\u0900-\u097f]+")


def _topic_keywords(facts: list[SourceFactV2], top_k: int = 10) -> set[str]:
    counts: Counter[str] = Counter()
    for f in facts:
        txt = f.normalized_representation or " ".join(f.original_surface_forms)
        for tok in _TOPIC_TOK_RE.split(normalize_text(txt).lower()):
            if len(tok) > 2:
                counts[tok] += 1
    return {w for w, _ in counts.most_common(top_k)}


def _topic_relevance(fact: SourceFactV2, topic_words: set[str]) -> float:
    if not topic_words:
        return 0.0
    txt = fact.normalized_representation or " ".join(fact.original_surface_forms)
    ftoks = {t for t in _TOPIC_TOK_RE.split(normalize_text(txt).lower()) if len(t) > 2}
    if not ftoks:
        return 0.0
    return round(min(1.0, len(ftoks & topic_words) / min(4, len(topic_words))), 4)


def _score_fact_salience(
    fact: SourceFactV2,
    index: int,
    total: int,
    *,
    topic_words: set[str] | None = None,
) -> tuple[float, bool, str, float, list[str]]:
    """Score salience independently of document position so critical later qualifications are never starved."""
    score = 0.0
    reasons: list[str] = []
    surface = " ".join(fact.original_surface_forms)

    # Moderate position bonus (must not dominate critical numbers/qualifications in paragraphs 2-4!)
    if index == 0:
        score += 0.16
        reasons.append("lead_position")
    elif total > 1 and index < max(2, total // 2):
        score += 0.06
        reasons.append("early_position")

    if fact.subject and fact.predicate:
        score += 0.18
        reasons.append("complete_subject_predicate")
    elif fact.subject or fact.predicate:
        score += 0.08
        reasons.append("partial_spo")

    has_qty = bool(fact.quantities)
    has_pct_or_bps = bool(
        re.search(
            r"\d+(?:\.\d+)?\s*(?:%|percent|प्रतिशत|bps|basis\s+points)",
            surface,
            re.IGNORECASE,
        )
    )
    has_range = bool(_RANGE_OR_THRESHOLD_RE.search(surface)) or "numerical_change_or_threshold" in fact.qualifiers
    has_temp = bool(fact.temporal)
    has_attr = bool(fact.attribution)
    has_qual = bool(_QUAL_RE.search(surface)) or fact.modality in {Modality.CONDITIONAL, Modality.POSSIBLE}
    has_conflict = bool(fact.metadata.get("has_source_conflict"))
    has_stakeholder = bool(_STAKEHOLDER_RE.search(surface))
    has_causal = bool(_CAUSAL_RE.search(surface) or fact.metadata.get("causal_parent"))

    if has_qty:
        score += 0.22
        reasons.append("contains_quantities")
    if has_pct_or_bps:
        score += 0.12
        reasons.append("headline_percentage_or_bps")
    if has_range:
        score += 0.10
        reasons.append("comparison_or_threshold")
    if has_temp:
        score += 0.14
        reasons.append("contains_temporal")
    if has_attr:
        score += 0.12
        reasons.append("has_attribution")
    if has_qual:
        score += 0.20
        reasons.append("qualification_or_proposal_status")
    if fact.qualifiers:
        score += 0.06
        reasons.append("has_qualifiers")
    if has_conflict:
        score += 0.18
        reasons.append("source_contradiction_preserved")
    if has_stakeholder:
        score += 0.14
        reasons.append("named_stakeholder")
    if has_causal:
        score += 0.14
        reasons.append("causal_or_consequence_relation")
    if _DECISION_MAKER_RE.search(surface):
        score += 0.12
        reasons.append("decision_body_attribution")

    topic_rel = _topic_relevance(fact, topic_words or set())
    if topic_rel >= 0.25:
        score += round(0.14 * topic_rel, 4)
        reasons.append("central_topic_relevance")

    if fact.validation_status != ValidationStatus.VALID:
        score -= 0.20
        reasons.append("ungrounded_penalty")

    must_not_omit = (
        index == 0
        or has_conflict
        or has_range
        or has_pct_or_bps
        or (has_qty and (has_temp or has_attr or bool(fact.subject)))
        or (has_qual and has_attr)
        or ("already implemented" in surface.lower() or "not yet" in surface.lower() or "depend on" in surface.lower() or "depend kareg" in surface.lower())
    )
    clamped = round(max(0.0, min(1.0, score)), 4)
    if must_not_omit:
        tier = "critical"
    elif clamped >= 0.42 or has_stakeholder or has_causal or has_attr:
        tier = "high"
    else:
        tier = "optional"

    return clamped, must_not_omit, tier, topic_rel, reasons


def build_coverage_plan(
    normalized: NormalizedFactInventory,
    *,
    fact_budget: int = 4,
    compression_target: str = "concise",
    relations: list[FactRelation] | None = None,
    clauses: list[ClauseUnit] | None = None,
    word_budget: int | None = None,
) -> CoveragePlan:
    """Rank facts into Critical/High/Optional tiers, apply qualification dependencies, and track omissions."""
    facts = [
        pair[1]
        for pair in sorted(
            enumerate(normalized.facts),
            key=lambda pair: (
                pair[1].evidence_spans[0].start_char if pair[1].evidence_spans else 10**9,
                pair[0],
            ),
        )
    ]
    topic_words = _topic_keywords(facts)
    scored: list[RankedFact] = []
    for idx, fact in enumerate(facts):
        score, critical, tier, topic_rel, reasons = _score_fact_salience(
            fact, idx, len(facts), topic_words=topic_words
        )
        scored.append(
            RankedFact(
                fact=fact,
                salience_score=score,
                must_not_omit=critical,
                priority_tier=tier,
                topic_relevance_score=topic_rel,
                reasons=reasons,
                selected=False,
            )
        )

    order_map = {f.fact_id: i for i, f in enumerate(facts)}
    tier_rank = {"critical": 0, "high": 1, "optional": 2}
    ranked = sorted(
        scored,
        key=lambda rf: (
            tier_rank.get(rf.priority_tier, 2),
            -rf.salience_score,
            order_map[rf.fact.fact_id],
        ),
    )

    valid_ranked = [rf for rf in ranked if rf.fact.validation_status == ValidationStatus.VALID]
    selected_ids_set: set[str] = set()
    for rf in valid_ranked:
        if len(selected_ids_set) < fact_budget:
            selected_ids_set.add(rf.fact.fact_id)

    # 5.1 Qualification dependency rule: pair selected propositions with critical/high qualifications & causal partners
    active_relations = list(relations or [])
    qual_types = {
        RelationType.QUALIFIES,
        RelationType.CONDITIONALLY_BOUNDS,
        RelationType.CONTRASTS,
        RelationType.EXPLAINS,
        RelationType.CAUSES,
        RelationType.TEMPORALLY_BOUNDS,
    }
    by_id = {rf.fact.fact_id: rf for rf in valid_ranked}
    required_qual_ids: list[str] = []
    # Allow slight budget extension (+2 max) ONLY to prevent orphaned proposals/thresholds losing mandatory qualification
    max_with_quals = fact_budget + min(2, max(0, len(valid_ranked) - fact_budget))
    for rel in active_relations:
        if rel.relationship_type not in qual_types:
            continue
        if rel.target_fact_id in selected_ids_set and rel.source_fact_id in by_id:
            partner = by_id[rel.source_fact_id]
            if partner.priority_tier in {"critical", "high"}:
                if partner.fact.fact_id not in required_qual_ids:
                    required_qual_ids.append(partner.fact.fact_id)
                if partner.fact.fact_id not in selected_ids_set and len(selected_ids_set) < max_with_quals:
                    selected_ids_set.add(partner.fact.fact_id)
        elif rel.source_fact_id in selected_ids_set and rel.target_fact_id in by_id:
            partner = by_id[rel.target_fact_id]
            if partner.priority_tier == "critical":
                if partner.fact.fact_id not in required_qual_ids:
                    required_qual_ids.append(partner.fact.fact_id)
                if partner.fact.fact_id not in selected_ids_set and len(selected_ids_set) < max_with_quals:
                    selected_ids_set.add(partner.fact.fact_id)

    selected: list[RankedFact] = []
    unselected: list[RankedFact] = []
    omission_reasons: dict[str, str] = {}
    for rf in ranked:
        if rf.fact.fact_id in selected_ids_set:
            reasons = list(rf.reasons)
            if rf.fact.fact_id in required_qual_ids and "paired_qualification_dependency" not in reasons:
                reasons.append("paired_qualification_dependency")
            selected.append(rf.model_copy(update={"selected": True, "reasons": reasons}))
        else:
            unselected.append(rf.model_copy(update={"selected": False}))
            if rf.fact.validation_status != ValidationStatus.VALID:
                omission_reasons[rf.fact.fact_id] = "invalid_or_unverified_evidence_span"
            elif rf.priority_tier == "optional":
                omission_reasons[rf.fact.fact_id] = f"optional_detail_under_{compression_target}_budget"
            else:
                omission_reasons[rf.fact.fact_id] = f"exceeded_fact_budget({fact_budget})"

    selected.sort(key=lambda rf: order_map[rf.fact.fact_id])

    critical_facts = [rf for rf in selected + unselected if rf.priority_tier == "critical"]
    optional_facts = [rf for rf in selected + unselected if rf.priority_tier == "optional"]
    crit_ids = [rf.fact.fact_id for rf in critical_facts]
    high_ids = [rf.fact.fact_id for rf in selected + unselected if rf.priority_tier == "high"]
    opt_ids = [rf.fact.fact_id for rf in optional_facts]
    sel_ids = [rf.fact.fact_id for rf in selected]
    om_ids = [rf.fact.fact_id for rf in unselected]
    sel_clause_ids = [
        str(rf.fact.metadata["clause_id"])
        for rf in selected
        if rf.fact.metadata.get("clause_id")
    ]

    est_words = sum(len((rf.fact.original_surface_forms[0] if rf.fact.original_surface_forms else rf.fact.normalized_representation or "").split()) for rf in selected)
    default_wb = {"short": 75, "concise": 130, "detailed": 220}.get(compression_target, 130)
    comp_budget = word_budget or default_wb

    coverage_risks: list[str] = []
    omitted_crit = [rf.fact.fact_id for rf in unselected if rf.priority_tier == "critical" and rf.fact.validation_status == ValidationStatus.VALID]
    if omitted_crit:
        coverage_risks.append(f"omitted_critical_facts:{','.join(omitted_crit)}")
    if est_words > comp_budget * 1.35:
        coverage_risks.append(f"estimated_words({est_words})_exceeds_compression_budget({comp_budget})")

    expected_cov = round(len(selected) / len(facts), 4) if facts else 0.0
    return CoveragePlan(
        document_id=normalized.document_id,
        fact_budget=fact_budget,
        selected_facts=selected,
        unselected_facts=unselected,
        critical_facts=critical_facts,
        optional_facts=optional_facts,
        omitted_facts=list(unselected),
        must_include_fact_ids=crit_ids,
        critical_fact_ids=crit_ids,
        high_priority_fact_ids=high_ids,
        optional_fact_ids=opt_ids,
        selected_fact_ids=sel_ids,
        omitted_fact_ids=om_ids,
        selected_clause_ids=sel_clause_ids,
        required_qualification_ids=required_qual_ids,
        dependency_relations=active_relations,
        expected_coverage_ratio=expected_cov,
        compression_target=compression_target,
        compression_budget=comp_budget,
        estimated_word_count=est_words,
        coverage_risks=coverage_risks,
        omission_reasons=omission_reasons,
    )
