# FactIndic — Multilingual Evidence-Grounded Factual Summarization

FactIndic is a modular, auditable multilingual summarization system designed to reduce unsupported and contradicted claims across **Hindi (Devanagari)**, **English (Latin)**, **Devanagari Hinglish**, and **Roman Hinglish** without relying on external proprietary LLM APIs or task-specific training.

---

## 1. Architecture Overview (Stages A–H)

1. **Stage A — Source Ingestion** (`src/factindic/v4/ingestion.py`): Preserves immutable source text with SHA-256 `source_hash`, character-offset sentence segmentation, language ID, and script detection.
2. **Stage B — Source Fact Inventory** (`src/factindic/transformer_arch/engine.py`, `src/factindic/fact_inventory/`): Extracts structured `SourceFactV2` propositions (`subject`, `predicate`, `object`, `polarity`, `modality`, `attribution`, `quantities`, `temporal`, verbatim `evidence_spans`) with explicit `InventoryCompletenessStatus` (`complete`, `partial`, `failed`, `uncertain`).
   - Primary extractor: `SentenceAnchoredTransformerExtractor` (`LiquidAI/LFM3-1.7B` with `262,144`-token document context, salience gating, assistant JSON prefill, `JSONBraceClosureStopper`, zero-shot polarity cross-check, and source-only attribution verification).
   - PyTorch dual-stream neural blueprint: `src/factindic/transformer_arch/model.py` (`FactIndicDualStreamTransformer`, `ScriptAwareEmbedding`, `DualStreamDecoderLayer`, `PointerCopyHead`) — documented in `docs/IMPLEMENTATION_STATUS.md` as an offline architectural prototype (not invoked in zero-training inference).
3. **Stage C — Normalization & Deduplication** (`src/factindic/v4/normalizer.py`): Merges compatible duplicates while preserving contradictory source pairs (`conflict_pairs`).
4. **Stage D — Salience & Coverage Planning** (`src/factindic/v4/planner.py`): Ranks validated facts into `CoveragePlan` (`critical`, `high`, `optional` priority tiers, `critical_facts`, `optional_facts`, `omitted_facts`, topic relevance, and compression targets).
5. **Stage E — Grounded Summary Generation** (`src/factindic/v4/generator.py`): `GroundedPlanSummarizer` + `LFM3PlanSummaryBackend` synthesizes fluent prose conditioned strictly on `CoveragePlan`, enforcing script-drift/expression gates and automatic fallback to deterministic synthesis (`expressed_fact_ids` tracked separately from `used_fact_ids`).
6. **Stage F — Proposition Verification** (`src/factindic/v4/verifier.py`): Verifies every summary claim against `NormalizedFactInventory` and source evidence spans using deterministic entity, SPO, polarity, modality, attribution, numeric, unit, causal, and temporal checks plus `TransformersNLI` (`MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli`), emitting `Summary -> SourceFactV2 -> Source` `trace_links`.
7. **Stage G — Independent Coverage Verification** (`src/factindic/v4/coverage.py`): Separately measures `critical_fact_coverage`, `selected_fact_coverage`, `quantitative_preservation_rate`, `attribution_preservation_rate`, `source_completeness_ratio`, `important_omissions`, and `potential_over_compression`.
8. **Stage H — Conservative Revision & Artifact Persistence** (`src/factindic/v4/reviser.py`, `src/factindic/v4/pipeline.py`): Removes unsupported/unrepairable claims, repairs contradictions only from validated matched source facts, recomputes verification and coverage, and exports auditable artifacts (`summary.md`, `facts.json`, `coverage.json`, `verification.json`, `run_metadata.json`).

---

## 2. Supported Language & Script Categories

- **Hindi (`hi`, Devanagari):** `XL-Sum` / `ILSUM` Hindi
- **English (`en`, Latin):** `XL-Sum` English
- **Devanagari Hinglish (`hi_en`, Devanagari + Latin terms):** `MUTANT`
- **Roman Hinglish (`hi_en`, Latin):** `HingE` / conversational code-mixed text

---

## 3. Environment & Quickstart

FactIndic runs locally on an NVIDIA RTX 4050 (6 GB VRAM, `~3.3 GB` peak model load) as well as CPU fallback (`--device cpu --no-nli --no-llm-summary`).

```bash
# Run end-to-end pipeline with zero-training Transformer extractor, NLI verifier, and artifact export
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=src python scripts/run_factindic_v4.py \
  --text "आरबीआई ने 2026 में रेपो रेट 6.5% पर स्थिर रखा। गवर्नर मल्होत्रा ने महंगाई जोखिम की चेतावनी दी।" \
  --use-transformer-arch \
  --summary-length concise \
  --artifacts-dir outputs/run_demo \
  --trace

# Run 4-language demo (hi, en, devanagari_hinglish, roman_hinglish)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=src python scripts/run_factindic_v4.py \
  --use-transformer-arch --demo-4langs --artifacts-dir outputs/demo_4langs --trace

# Offline / CPU-only deterministic execution (no HF model download required)
PYTHONPATH=src python scripts/run_factindic_v4.py \
  --text "RBI kept the repo rate unchanged at 6.5% on Friday." \
  --no-nli --no-llm-summary --device cpu --artifacts-dir outputs/cpu_demo
```

### Key CLI Flags (`scripts/run_factindic_v4.py`)

- Inputs: `--text`, `--jsonl`, `--limit`, `--demo-4langs`
- Backends & Compute: `--use-transformer-arch`, `--use-lfm3` (`--lfm3-mode p1|comprehensive`), `--device auto|cpu|cuda`, `--no-nli`, `--no-llm-summary`
- Budgets & Targets: `--output-lang hi|en|hi-en-deva|hi-en-roman`, `--summary-length short|concise|detailed`, `--max-words`, `--context-budget`, `--fact-budget`, `--gen-budget`, `--max-revisions`
- Outputs: `--out <file.json>`, `--artifacts-dir <dir>` (writes `summary.md`, `facts.json`, `coverage.json`, `verification.json`, `run_metadata.json`), `--trace`

### Local Web Application (FastAPI + Gruvbox Material Dark UI)

Launch the interactive browser workbench (`src/factindic/api/` + `src/factindic/web/`) locally on `http://127.0.0.1:8000`:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=src python scripts/run_factindic_web.py --host 127.0.0.1 --port 8000
```

- **Endpoints:** `GET /api/health` (GPU/VRAM & model state), `GET /api/examples` (4-language samples), `POST /api/summarize` (full Stages A–H execution reusing loaded `LFM3-1.7B` & `TransformersNLI` weights), `POST /api/unload` (reclaim VRAM).
- **UI Panels:** Source editor + controls, Draft vs Revised diff, Claims verification matrix, `SourceFactV2` inventory, clickable exact-span source evidence highlighter, Stage D–H coverage/revision trace, and raw JSON/artifact export.

---

## 4. Verification & Reproducible Benchmarks

### Unit & Integration Tests

```bash
# Offline regression suite (mocked models + FastAPI TestClient, runs anywhere; 90 passed, 1 skipped GPU test)
PYTHONPATH=src pytest -q

# Include live GPU inference integration test
FACTINDIC_RUN_GPU_TESTS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=src pytest -q
```

### Preserved Extraction Baseline (12-Document Diagnostic Set)

*(Frozen Iteration 3 artifact: `evaluation/results/phase_b3/transformer_arch_eval.json`; see `FACTINDIC_TRANSFORMER_ARCHITECTURE_REPORT.md` and `docs/IMPLEMENTATION_STATUS.md`.)*

| Configuration | Predicted Facts | Precision | Recall | Fact F1 | Hindi F1 | `en` F1 | `devanagari_hinglish` F1 | `roman_hinglish` F1 | Span Validity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Deterministic` | 25 | 0.3600 | 0.6000 | 0.4500 | 0.2222 | 0.7692 | 0.4000 | 0.0000 | 1.0000 |
| `LFM3-1.7B P1` | 12 | 0.5833 | 0.4667 | 0.5185 | 0.0000 | 0.6667 | 0.3333 | 0.6667 | 1.0000 |
| `Transformer Arch (Iter 3)` | 18 | **0.8333** | **1.0000** | **0.9091** | **0.8571** | **0.9091** | **0.8889** | **1.0000** | **1.0000** |

### Phase I Summary Quality Ablation (`evaluation/results/phase_b3/phase_i_summary_ablation.json`)

| System | Unsupported Claims | Contradicted Claims | Critical Fact Recall | Important Omission Doc Rate | Evidence Validity | Attribution Fidelity | Compression Ratio | Language Preservation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `direct_lfm3_no_sfi` (no SFI) | 0.2000 | 0.1667 | 0.8750 | 0.1667 | 1.0000 | 1.0000 | 0.9101 | 1.0000 |
| `deterministic_v4` | 0.0000 | 0.0000 | 0.3958 | 0.2500 | 0.5000 | 1.0000 | 0.5340 | 1.0000 |
| `lfm3_p1_v4` | 0.0000 | 0.1000 | 0.6356 | 0.6667 | 0.8148 | 0.8063 | 0.5261 | 0.9167 |
| **`transformer_arch_v4_sfi`** | **0.0000** | **0.0000** | **0.9583** | **0.0833** | **1.0000** | **1.0000** | **0.6703** | **1.0000** |

---

## 5. Evaluation Datasets & Known Limitations

- **Balanced 100-doc pending human review pack:** Generated cleanly from non-test corpora (`evaluation/datasets/phase_i_100doc_human_review.jsonl` & `evaluation/datasets/phase_i_100doc_human_review_sheet.csv`; `25` documents per category) alongside prior 40-doc (`evaluation/datasets/phase_b2_40doc_human_benchmark.jsonl`) and 12-doc seed (`evaluation/datasets/phase_b_source_fact_benchmark.jsonl`) sets.
- **Limitations:**
  1. Benchmark numbers on the 12-document development set remain **diagnostic** until independent human annotators sign off on the 40-doc / 100-doc review sheets.
  2. When `LFM3PlanSummaryBackend` exhibits cross-script translation drift or omits selected facts in Stage E, the grounded fallback preserves factual accuracy and language using verified source propositions (`original_surface_forms`) rather than paraphrasing across scripts.
  3. `FactIndicDualStreamTransformer` (`model.py`) is an untrained architectural blueprint validated only for forward tensor/head invariants in unit tests.
