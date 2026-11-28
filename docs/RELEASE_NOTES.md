# FactIndic Release Notes — `v1.0.0` (`release/factindic-v1.0.0`)

## Included Production Components
- **FactIndic v4 Pipeline** ([pipeline.py](file:///home/parth/ak/temp_project_nlp/src/factindic/v4/pipeline.py)): Stages A–H with smart multilingual clause segmentation, fact relation graph, qualification-aware coverage planner, grounded synthesis + repetition cleaner, hybrid verification (`TransformersNLI` + deterministic checks), conservative multi-fact revision, and 7-artifact export.
- **Production Configuration & Runtime** ([configuration.py](file:///home/parth/ak/temp_project_nlp/src/factindic/runtime/configuration.py), [production.yaml](file:///home/parth/ak/temp_project_nlp/configs/production/production.yaml)): Startup-validated config, pinned revisions (`LiquidAI/LFM3-1.7B @ 1da06bec6a81`, `MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli @ 0a71e92a985b6e1ad1828cf67ce9c459639c1dca`), `offline_mode` (`local_files_only`), and `X-Request-ID` logging.
- **FastAPI + Gruvbox Material Dark UI** ([app.py](file:///home/parth/ak/temp_project_nlp/src/factindic/api/app.py), [service.py](file:///home/parth/ak/temp_project_nlp/src/factindic/api/service.py), [index.html](file:///home/parth/ak/temp_project_nlp/src/factindic/web/index.html)): Added `/api/ready` and `/api/config`; isolated `/api/examples` from `evaluation/datasets/`.

## Isolated / Unchanged Components
- **Frozen Iteration 3 Baseline:** `evaluation/results/phase_b3/transformer_arch_eval.json` and `phase-a-baseline-freeze` tag remain untouched; `build_v4_transformer_pipeline()` retains `enable_clause_coverage=False` by default.
- **Research Prototype:** `FactIndicDualStreamTransformer` ([model.py](file:///home/parth/ak/temp_project_nlp/src/factindic/transformer_arch/model.py)) remains isolated as an untrained PyTorch architectural module.

## Bug Fixes Included in Release
- Fixed `AttributeError` in `reviser.py` (`claim_rec.reasons` vs `claim_rec.reason`) discovered in live server logs.
- Fixed `service.py` logging `result.language.value` instead of missing `result.ingested`.
- Removed sample-specific tokens (`Zomato`, `Swiggy`, `Sanjay Malhotra`) from production clause/planner regexes.
