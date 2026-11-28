"""Stage B: Evidence-linked Source Fact Inventory extraction (Deterministic + optional LFM3 P1)."""

from __future__ import annotations

from factindic.fact_inventory import (
    ComprehensiveLLMFactExtractor,
    DeterministicFactExtractor,
    SourceFactInventory,
    StructuredLLMFactExtractor,
    ValidationStatus,
    validate_inventory_evidence,
)
from factindic.fact_inventory.schema import InventoryCompletenessStatus
from factindic.fact_inventory.prompts_b2 import build_prompt
from factindic.language.normalization import normalize_text
from factindic.language.script_id import detect_scripts
from factindic.schemas import Document, ScriptType
from factindic.v4.clause_segmenter import reconstruct_clause_facts, segment_document_clauses
from factindic.v4.schemas import ClauseUnit, IngestedDocument


def _category_from_doc(doc: IngestedDocument) -> str:
    lang = doc.language.value
    scripts = set(doc.scripts)
    if lang == "hi":
        return "hi"
    if lang == "en":
        return "en"
    if ScriptType.DEVANAGARI in scripts:
        return "devanagari_hinglish"
    if ScriptType.LATIN in scripts:
        return "roman_hinglish"
    return "en"


def extract_source_inventory(
    ingested: IngestedDocument,
    *,
    deterministic_extractor: DeterministicFactExtractor | None = None,
    llm_extractor: StructuredLLMFactExtractor | ComprehensiveLLMFactExtractor | None = None,
    enable_clause_segmentation: bool = True,
) -> tuple[SourceFactInventory, str | None, list[str]]:
    """Extract & validate SourceFactV2 items; returns (inventory, prompt_sha256, failures)."""
    det = deterministic_extractor or DeterministicFactExtractor()
    doc: Document = ingested.document
    det_inv = det.extract(doc)

    failures: list[str] = []
    prompt_sha: str | None = None
    extra_meta: dict = {}
    combined_facts = list(det_inv.facts)
    clauses: list[ClauseUnit] = []

    if enable_clause_segmentation:
        clauses = segment_document_clauses(doc)
        clause_inv = reconstruct_clause_facts(doc, clauses)
        extra_meta["clauses"] = [c.model_dump(mode="json") for c in clauses]
        extra_meta["clause_count"] = len(clauses)

        # Group clause facts by source sentence to detect genuinely multi-clause decompositions
        cf_by_sid: dict[str, list] = {}
        for cf in clause_inv.facts:
            sid = cf.source_sentence_ids[0] if cf.source_sentence_ids else ""
            cf_by_sid.setdefault(sid, []).append(cf)
        multi_clause_sids = {sid for sid, items in cf_by_sid.items() if sid and len(items) >= 2}

        # For multi-clause sentences (e.g., main + causal/qualification), prefer the decomposed ClauseUnit facts
        # over a coarse sentence-level fact (deterministic or hybrid) when all quantities and >=80% tokens are covered.
        filtered_combined = []
        for ef in combined_facts:
            ef_sid = ef.source_sentence_ids[0] if ef.source_sentence_ids else ""
            if ef_sid in multi_clause_sids:
                c_list = cf_by_sid.get(ef_sid, [])
                c_surf = " ".join(c.original_surface_forms[0] for c in c_list if c.original_surface_forms).lower()
                e_surf = (ef.original_surface_forms[0] if ef.original_surface_forms else ef.normalized_representation or "").lower()
                c_nums = {q.normalized_value for c in c_list for q in c.quantities}
                e_nums = {q.normalized_value for q in ef.quantities}
                if e_nums.issubset(c_nums) and (
                    not e_surf or len(set(e_surf.split()) & set(c_surf.split())) / max(1, len(set(e_surf.split()))) >= 0.70
                ):
                    continue
            filtered_combined.append(ef)
        combined_facts = filtered_combined

        existing_spans = {
            (sp.start_char, sp.end_char)
            for f in combined_facts
            for sp in f.evidence_spans
        }
        existing_sids = {sid for f in combined_facts for sid in f.source_sentence_ids}
        for cf in clause_inv.facts:
            sp_key = (cf.evidence_spans[0].start_char, cf.evidence_spans[0].end_char) if cf.evidence_spans else None
            cf_sid = cf.source_sentence_ids[0] if cf.source_sentence_ids else ""
            is_sub_clause = cf.metadata.get("clause_type") not in {None, "main"}
            covers_new_sent = not any(sid in existing_sids for sid in cf.source_sentence_ids)
            if sp_key and sp_key not in existing_spans and (is_sub_clause or covers_new_sent or cf_sid in multi_clause_sids):
                combined_facts.append(cf)
                existing_spans.add(sp_key)
                existing_sids.update(cf.source_sentence_ids)
            elif sp_key in existing_spans:
                for ef in combined_facts:
                    if ef.evidence_spans and (ef.evidence_spans[0].start_char, ef.evidence_spans[0].end_char) == sp_key:
                        ef.metadata.setdefault("clause_id", cf.metadata.get("clause_id"))
                        ef.metadata.setdefault("clause_type", cf.metadata.get("clause_type"))
                        ef.metadata.setdefault("causal_parent", cf.metadata.get("causal_parent"))
                        ef.metadata.setdefault("contrast_parent", cf.metadata.get("contrast_parent"))
                        ef.metadata.setdefault("qualification_parent", cf.metadata.get("qualification_parent"))
                        break

    if llm_extractor is not None:
        cat = _category_from_doc(ingested)
        pspec = build_prompt("P1", model_key="lfm3", category=cat)
        prompt_sha = pspec.sha256
        try:
            if isinstance(llm_extractor, ComprehensiveLLMFactExtractor):
                llm_inv, understanding, reconciliation = llm_extractor.extract_comprehensive(doc)
                extra_meta["document_understanding"] = (
                    understanding.model_dump(mode="json") if understanding else None
                )
                extra_meta["reconciliation"] = reconciliation.model_dump(mode="json")
                if not reconciliation.is_complete_inventory:
                    failures.append(
                        f"incomplete_comprehensive_inventory:{','.join(reconciliation.warnings)}"
                    )
            else:
                llm_inv = llm_extractor.extract(doc, system_prompt=pspec.system_prompt)

            for idx, fact in enumerate(llm_inv.facts, start=1):
                # Never fabricate offsets; unresolved quotations stay INVALID/PARTIAL
                tagged = fact.model_copy(
                    update={
                        "fact_id": f"{doc.document_id}_llm_{idx:03d}",
                        "metadata": {
                            **fact.metadata,
                            "language": ingested.language.value,
                            "scripts": [s.value for s in detect_scripts(" ".join(fact.original_surface_forms) or doc.text)],
                        },
                    }
                )
                combined_facts.append(tagged)
        except Exception as exc:
            failures.append(f"llm_extraction_failed:{type(exc).__name__}:{exc}")

    # Annotate deterministic facts with language/script metadata if absent
    for f in combined_facts:
        if "language" not in f.metadata:
            f.metadata["language"] = ingested.language.value
            f.metadata["scripts"] = [s.value for s in ingested.scripts]

    merged_inv = SourceFactInventory(
        document_id=doc.document_id,
        language=ingested.language,
        scripts=ingested.scripts,
        extraction_method=det_inv.extraction_method if llm_extractor is None else det_inv.extraction_method,
        facts=combined_facts,
        metadata={
            **det_inv.metadata,
            "source_hash": ingested.source_hash,
            "deterministic_count": len(det_inv.facts),
            "llm_enabled": llm_extractor is not None,
            "prompt_sha256": prompt_sha,
            **extra_meta,
        },
    )
    validate_inventory_evidence(doc.text, merged_inv, update_facts=True)
    # Mark unaligned facts explicitly in metadata for downstream filtering/reporting
    valid_cnt = 0
    for f in merged_inv.facts:
        if f.validation_status != ValidationStatus.VALID:
            f.metadata["unresolved_evidence"] = True
        else:
            valid_cnt += 1
    merged_inv.metadata["raw_fact_count"] = len(merged_inv.facts)
    merged_inv.metadata["validated_fact_count"] = valid_cnt

    comp_reasons: list[str] = list(det_inv.completeness_reasons)
    if failures:
        comp_reasons.extend(failures)

    if not merged_inv.facts and doc.text.strip():
        comp_status = InventoryCompletenessStatus.FAILED
        if "no_facts_extracted" not in comp_reasons:
            comp_reasons.append("no_facts_extracted")
    elif llm_extractor is not None and isinstance(llm_extractor, ComprehensiveLLMFactExtractor):
        rec_meta = extra_meta.get("reconciliation") or {}
        if rec_meta.get("is_complete_inventory") and valid_cnt == len(merged_inv.facts) and not failures:
            comp_status = InventoryCompletenessStatus.COMPLETE
        else:
            comp_status = (
                InventoryCompletenessStatus.UNCERTAIN
                if not rec_meta.get("understanding_ok", True)
                else InventoryCompletenessStatus.PARTIAL
            )
    elif llm_extractor is None and det_inv.completeness_status != InventoryCompletenessStatus.UNCERTAIN:
        comp_status = det_inv.completeness_status
        if valid_cnt < len(merged_inv.facts) and comp_status == InventoryCompletenessStatus.COMPLETE:
            comp_status = InventoryCompletenessStatus.PARTIAL
            comp_reasons.append("unresolved_evidence_spans")
    else:
        seg_cnt = len(doc.segments) if doc.segments else 0
        covered_sids = {sid for f in merged_inv.facts for sid in f.source_sentence_ids}
        llm_facts_only = [f for f in merged_inv.facts if "_llm_" in f.fact_id]
        llm_sids = {sid for f in llm_facts_only for sid in f.source_sentence_ids}
        if failures or valid_cnt < len(merged_inv.facts):
            comp_status = InventoryCompletenessStatus.PARTIAL
        elif llm_extractor is not None and seg_cnt > 1 and (len(llm_facts_only) < seg_cnt and len(llm_sids) < seg_cnt):
            comp_status = InventoryCompletenessStatus.PARTIAL
            comp_reasons.append(f"llm_partial_segments={len(llm_facts_only)}/{seg_cnt}")
        elif seg_cnt > 1 and covered_sids and len(covered_sids) < seg_cnt:
            comp_status = InventoryCompletenessStatus.PARTIAL
            comp_reasons.append(f"covered_segments={len(covered_sids)}/{seg_cnt}")
        else:
            comp_status = InventoryCompletenessStatus.COMPLETE

    merged_inv = merged_inv.model_copy(
        update={
            "completeness_status": comp_status,
            "completeness_reasons": list(dict.fromkeys(comp_reasons)),
        }
    )
    return merged_inv, prompt_sha, failures
