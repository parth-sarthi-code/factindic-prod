# FactIndic Production Architecture (`v1.0.0`)

## 1. Real Production Inference Path

FactIndic executes an 8-stage evidence-grounded pipeline (`FactIndicV4Pipeline` in [pipeline.py](file:///home/parth/ak/temp_project_nlp/src/factindic/v4/pipeline.py)) served via FastAPI ([app.py](file:///home/parth/ak/temp_project_nlp/src/factindic/api/app.py), [service.py](file:///home/parth/ak/temp_project_nlp/src/factindic/api/service.py)):

1. **Input Validation & Language/Script ID** ([ingestion.py](file:///home/parth/ak/temp_project_nlp/src/factindic/v4/ingestion.py)): Rejects blank or oversized inputs (`max_input_chars`), detects `en`, `hi`, `hi_en` (Devanagari/Roman Hinglish), and script metadata.
2. **Source Fact Inventory Extraction** ([inventory.py](file:///home/parth/ak/temp_project_nlp/src/factindic/v4/inventory.py), [engine.py](file:///home/parth/ak/temp_project_nlp/src/factindic/transformer_arch/engine.py)):
   - Runs `DeterministicFactExtractor` or `SentenceAnchoredTransformerExtractor` (backed by pinned `LiquidAI/LFM3-1.7B @ 1da06bec6a81` with constrained JSON decoding via `JSONBraceClosureStopper`).
   - Runs smart multilingual clause decomposition ([clause_segmenter.py](file:///home/parth/ak/temp_project_nlp/src/factindic/v4/clause_segmenter.py)) preserving exact immutable source character offsets.
   - Validates every fact against exact source spans (`validate_inventory_evidence`).
3. **Normalization & Conflict-Preserving Deduplication** ([normalizer.py](file:///home/parth/ak/temp_project_nlp/src/factindic/v4/normalizer.py)): Deduplicates compatible claims without merging opposite polarities, numbers, or attributions.
4. **Fact Relationship Graph** ([relations.py](file:///home/parth/ak/temp_project_nlp/src/factindic/v4/relations.py)): Builds explicit `qualifies`, `causes`, `contrasts`, `attributes`, `temporally_bounds`, `conditionally_bounds`, `affects`, `elaborates` links from clause structure and explicit discourse connectors.
5. **Qualification-Aware Coverage Planner** ([planner.py](file:///home/parth/ak/temp_project_nlp/src/factindic/v4/planner.py)): Ranks facts into `critical`, `high`, and `optional` tiers with `must_not_omit` qualification dependency pairing and omission tracking.
6. **Grounded Synthesis** ([generator.py](file:///home/parth/ak/temp_project_nlp/src/factindic/v4/generator.py)): `LFM3PlanSummaryBackend` synthesizes prose constrained to selected facts and relations, gated by script preservation, polarity markers, Roman Hinglish vocabulary fidelity, and `must_not_omit` completeness, with automatic fallback to `deterministic_clause_synthesizer_v2_fallback` and `detect_and_clean_repetition`.
7. **Verification & Coverage Audit** ([verifier.py](file:///home/parth/ak/temp_project_nlp/src/factindic/v4/verifier.py), [coverage.py](file:///home/parth/ak/temp_project_nlp/src/factindic/v4/coverage.py)): Combines deterministic numeric, temporal, unit, entity, polarity, modality, causal, and attribution checks with `TransformersNLI` (`MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli @ 0a71e92a985b6e1ad1828cf67ce9c459639c1dca`).
8. **Conservative Revision & Artifacts** ([reviser.py](file:///home/parth/ak/temp_project_nlp/src/factindic/v4/reviser.py), [pipeline.py](file:///home/parth/ak/temp_project_nlp/src/factindic/v4/pipeline.py)): Repairs or removes unsupported/contradicted claims conservatively and optionally writes 7 audit artifacts (`clauses.json`, `facts.json`, `fact_relations.json`, `coverage.json`, `verification.json`, `summary.md`, `run_metadata.json`).

---

## 2. Component Classification

| Component | Classification | Notes |
| :--- | :--- | :--- |
| `src/factindic/v4/*`, `api/*`, `runtime/*`, `web/*` | **Production** | Core runtime, validated config, FastAPI server, and UI. |
| `src/factindic/fact_inventory/*`, `verification/*`, `language/*`, `ingestion/*`, `extraction/*`, `segmentation/*`, `evidence/*` | **Production** | Shared extraction, NLI, normalization, and evidence primitives. |
| `src/factindic/transformer_arch/engine.py`, `constrained_decoding.py` | **Production** | Live `LFM3-1.7B` inference wrapper & constrained JSON decoder. |
| `src/factindic/transformer_arch/model.py` (`FactIndicDualStreamTransformer`) | **Research** | Standalone untrained PyTorch prototype; **not** loaded as trained production weights. |
| `src/factindic/experimental/*`, `src/factindic/summarization/groq_provider.py` | **Optional / Research** | Experimental prototypes / external provider helper; unused by default production runtime. |
| `src/factindic/evaluation/*`, `evaluation/*`, `scripts/run_*eval*.py`, `scripts/train_*.py` | **Evaluation / Research** | Benchmarks, QLoRA/mT5 training, regression runners; isolated from production runtime. |
| `tests/*` | **Evaluation / Test** | Unit, integration, generalization, and GPU smoke tests. |
