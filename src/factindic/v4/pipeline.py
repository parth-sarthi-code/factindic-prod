"""End-to-end FactIndic v4 Pipeline orchestrating Stages A-H."""

from __future__ import annotations

import json
import logging
from pathlib import Path
import time
from typing import Any

from factindic.fact_inventory import DeterministicFactExtractor, StructuredLLMFactExtractor
from factindic.schemas import Document, LanguageCode, ScriptType
from factindic.verification.verifier_base import ClaimVerifier
from factindic.v4.clause_segmenter import segment_document_clauses
from factindic.v4.coverage import verify_coverage
from factindic.v4.generator import GroundedPlanSummarizer, SummaryTextBackend
from factindic.v4.ingestion import ingest_source
from factindic.v4.inventory import extract_source_inventory
from factindic.v4.normalizer import normalize_and_deduplicate
from factindic.v4.planner import build_coverage_plan
from factindic.v4.relations import build_fact_relations
from factindic.v4.reviser import revise_summary_conservatively
from factindic.v4.schemas import ClauseUnit, FactIndicV4Result, FactRelation
from factindic.v4.verifier import FactIndicV4Verifier

logger = logging.getLogger(__name__)


class FactIndicV4Pipeline:
    """Modular end-to-end pipeline connecting Stages A through H of Architecture v4."""

    def __init__(
        self,
        *,
        deterministic_extractor: DeterministicFactExtractor | None = None,
        llm_extractor: StructuredLLMFactExtractor | None = None,
        summary_backend: SummaryTextBackend | None = None,
        claim_verifier: ClaimVerifier | None = None,
        fact_budget: int = 4,
        max_summary_sentences: int | None = None,
        max_summary_words: int | None = None,
        compression_target: str = "concise",
        max_revision_attempts: int = 2,
        enable_clause_coverage: bool = True,
    ) -> None:
        self.deterministic_extractor = deterministic_extractor or DeterministicFactExtractor()
        self.llm_extractor = llm_extractor
        self.summarizer = GroundedPlanSummarizer(
            llm_backend=summary_backend,
            max_sentences=max_summary_sentences,
            max_words=max_summary_words,
            compression_target=compression_target,
        )
        self.verifier = FactIndicV4Verifier(claim_verifier=claim_verifier)
        self.fact_budget = fact_budget
        self.compression_target = compression_target
        self.max_revision_attempts = max_revision_attempts
        self.enable_clause_coverage = enable_clause_coverage

    def run(
        self,
        text_or_doc: str | Document,
        *,
        document_id: str | None = None,
        reference_date: str | None = None,
        target_language: LanguageCode | None = None,
        target_script: ScriptType | None = None,
        compression_target: str | None = None,
        override_draft_text: str | None = None,
    ) -> FactIndicV4Result:
        t0 = time.perf_counter()
        warnings: list[str] = []
        failures: list[str] = []
        stage_statuses: dict[str, str] = {}

        # Stage A: Source ingestion
        ingested = ingest_source(
            text_or_doc, document_id=document_id, reference_date=reference_date
        )
        run_id = f"{ingested.document.document_id}_{ingested.source_hash[:12]}"
        stage_statuses["stage_a_ingestion"] = "ok"

        # Stage B: Source Fact Inventory (+ Smart Clause Segmentation)
        raw_inv, inv_prompt_sha, inv_failures = extract_source_inventory(
            ingested,
            deterministic_extractor=self.deterministic_extractor,
            llm_extractor=self.llm_extractor,
            enable_clause_segmentation=self.enable_clause_coverage,
        )
        failures.extend(inv_failures)
        if not raw_inv.facts:
            warnings.append("Stage B produced 0 source facts.")
        stage_statuses["stage_b_inventory"] = raw_inv.completeness_status.value

        clauses: list[ClauseUnit] = []
        if self.enable_clause_coverage:
            raw_clauses = raw_inv.metadata.get("clauses")
            if isinstance(raw_clauses, list) and raw_clauses:
                clauses = [ClauseUnit.model_validate(c) for c in raw_clauses]
            else:
                clauses = segment_document_clauses(ingested.document)

        # Stage C: Normalization & deduplication (+ Fact Relationship Graph)
        norm_inv = normalize_and_deduplicate(raw_inv)
        if norm_inv.conflict_pairs:
            warnings.append(f"Preserved {len(norm_inv.conflict_pairs)} source conflict pair(s).")
        stage_statuses["stage_c_normalization"] = "ok"

        fact_relations: list[FactRelation] = (
            build_fact_relations(norm_inv.facts, clauses, conflict_pairs=norm_inv.conflict_pairs)
            if self.enable_clause_coverage
            else []
        )

        # Stage D: Salience & coverage planning
        comp = compression_target or self.compression_target
        plan = build_coverage_plan(
            norm_inv,
            fact_budget=self.fact_budget,
            compression_target=comp,
            relations=fact_relations,
            clauses=clauses,
        )
        if not plan.selected_facts:
            warnings.append("Stage D selected 0 validated facts; falling back conservatively.")
        stage_statuses["stage_d_planning"] = "ok" if plan.selected_facts else "fallback"

        # Stage E: Grounded summary generation
        draft = self.summarizer.generate(
            ingested,
            plan,
            target_language=target_language,
            target_script=target_script,
            compression_target=comp,
        )
        if override_draft_text is not None:
            draft = draft.model_copy(
                update={"text": override_draft_text, "generator_name": "external_override"}
            )
        if draft.metadata.get("fallback_reason"):
            warnings.append(f"Stage E fell back to deterministic synthesis: {draft.metadata['fallback_reason']}")
        stage_statuses["stage_e_generation"] = (
            "fallback" if "fallback" in draft.generator_name else "ok"
        )

        # Stage F: Proposition-level verification
        init_ver = self.verifier.verify(draft.text, ingested, norm_inv)

        # Stage G: Coverage verification
        init_cov = verify_coverage(plan, draft.text)

        # Stage H: Bounded conservative revision + reverification
        rev_outcome = revise_summary_conservatively(
            draft.text,
            init_ver,
            ingested,
            norm_inv,
            self.verifier,
            max_attempts=self.max_revision_attempts,
        )
        final_cov = (
            verify_coverage(plan, rev_outcome.final_text)
            if rev_outcome.revision_count > 0
            else init_cov
        )
        stage_statuses["stage_f_verification"] = (
            "flagged"
            if any(k != "supported" for k in init_ver.status_counts)
            else "ok"
        )
        stage_statuses["stage_g_coverage"] = "over_compressed" if final_cov.potential_over_compression else "ok"
        stage_statuses["stage_h_revision"] = (
            "exhausted"
            if rev_outcome.exhausted_budget
            else ("revised" if rev_outcome.revision_count > 0 else "clean")
        )

        config_meta: dict[str, Any] = {
            "deterministic_extractor": self.deterministic_extractor.name,
            "llm_extractor": self.llm_extractor.name if self.llm_extractor else None,
            "inventory_prompt_sha256": inv_prompt_sha,
            "summary_generator": draft.generator_name,
            "summary_prompt_sha256": draft.prompt_sha256,
            "fact_budget": self.fact_budget,
            "compression_target": comp,
            "max_revision_attempts": self.max_revision_attempts,
        }

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        logger.info(
            "FactIndicV4 finished doc=%s run=%s lang=%s facts=%d revisions=%d latency=%.1fms",
            ingested.document.document_id,
            run_id,
            ingested.language.value,
            len(norm_inv.facts),
            rev_outcome.revision_count,
            elapsed_ms,
        )

        return FactIndicV4Result(
            run_id=run_id,
            document_id=ingested.document.document_id,
            source_hash=ingested.source_hash,
            language=ingested.language,
            scripts=ingested.scripts,
            raw_inventory=raw_inv,
            normalized_inventory=norm_inv,
            clauses=clauses,
            fact_relations=fact_relations,
            coverage_plan=plan,
            draft_summary=draft,
            initial_verification=init_ver,
            initial_coverage=init_cov,
            revision_outcome=rev_outcome,
            final_coverage=final_cov,
            stage_statuses=stage_statuses,
            warnings=warnings,
            failures=failures,
            config_metadata=config_meta,
            latency_ms=elapsed_ms,
        )


def write_run_artifacts(result: FactIndicV4Result, out_dir: Path) -> dict[str, Path]:
    """Persist auditable run artifacts (`clauses.json`, `facts.json`, `fact_relations.json`, `coverage.json`, `verification.json`, `summary.md`, `run_metadata.json`)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    summary_md = "\n".join(
        [
            f"# FactIndic v4 Summary — `{result.document_id}`",
            "",
            f"- **Run ID:** `{result.run_id}`",
            f"- **Source SHA-256:** `{result.source_hash}`",
            f"- **Detected Language / Scripts:** `{result.language.value}` / `{[s.value for s in result.scripts]}`",
            f"- **Generator:** `{result.draft_summary.generator_name}` (`fallback={result.draft_summary.metadata.get('fallback_used', False)}`)",
            f"- **Verification Statuses:** `{result.revision_outcome.final_verification.status_counts}`",
            f"- **Critical Coverage:** `{result.final_coverage.critical_fact_coverage}`",
            "",
            "## Final Summary",
            "",
            result.revision_outcome.final_text or "_No verified claims produced._",
            "",
        ]
    )
    p_sum = out_dir / "summary.md"
    p_sum.write_text(summary_md, encoding="utf-8")
    paths["summary.md"] = p_sum

    p_clauses = out_dir / "clauses.json"
    p_clauses.write_text(
        json.dumps([c.model_dump(mode="json") for c in result.clauses], indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    paths["clauses.json"] = p_clauses

    p_facts = out_dir / "facts.json"
    p_facts.write_text(result.normalized_inventory.model_dump_json(indent=2) + "\n", encoding="utf-8")
    paths["facts.json"] = p_facts

    p_rels = out_dir / "fact_relations.json"
    p_rels.write_text(
        json.dumps([r.model_dump(mode="json") for r in result.fact_relations], indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    paths["fact_relations.json"] = p_rels

    cov_payload = {
        "coverage_plan": result.coverage_plan.model_dump(mode="json"),
        "initial_coverage": result.initial_coverage.model_dump(mode="json"),
        "final_coverage": result.final_coverage.model_dump(mode="json"),
    }
    p_cov = out_dir / "coverage.json"
    p_cov.write_text(json.dumps(cov_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    paths["coverage.json"] = p_cov

    ver_payload = {
        "initial_verification": result.initial_verification.model_dump(mode="json"),
        "revision_outcome": result.revision_outcome.model_dump(mode="json"),
    }
    p_ver = out_dir / "verification.json"
    p_ver.write_text(json.dumps(ver_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    paths["verification.json"] = p_ver

    meta_payload = {
        "run_id": result.run_id,
        "document_id": result.document_id,
        "source_hash": result.source_hash,
        "language": result.language.value,
        "scripts": [s.value for s in result.scripts],
        "stage_statuses": result.stage_statuses,
        "config_metadata": result.config_metadata,
        "warnings": result.warnings,
        "failures": result.failures,
        "latency_ms": result.latency_ms,
    }
    p_meta = out_dir / "run_metadata.json"
    p_meta.write_text(json.dumps(meta_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    paths["run_metadata.json"] = p_meta
    return paths
