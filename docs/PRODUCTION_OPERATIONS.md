# FactIndic Production Operations

## 1. Endpoints
| Method & Path | Purpose |
| :--- | :--- |
| `GET /api/health` | Runtime & GPU VRAM allocation (`model_loaded`, `nli_loaded`, `resolved_revision`, `vram_allocated_mb`, `vram_total_mb`). |
| `GET /api/ready` | Startup readiness check (`ready`, `environment`, `examples_available`, `offline_mode`). |
| `GET /api/config` | Safe, non-secret view of active `ProductionConfig`. |
| `GET /api/examples` | Loads built-in multilingual UI examples from `configs/production/examples.json`. |
| `POST /api/summarize` | Executes `FactIndicV4Pipeline`; returns `X-Request-ID`, summary, facts, evidence spans, verification, coverage, and telemetry. |
| `POST /api/unload` | Safely unloads GPU weights and runs `torch.cuda.empty_cache()`. |

## 2. Error Handling & Concurrency
- **Blank / Oversized Input:** Returns HTTP `400` (`source_text` empty or exceeding `max_input_chars`, or `422` from Pydantic bounds).
- **Concurrent Overload:** Inference acquires `FactIndicRuntimeService._lock` with bounded timeout; returns HTTP `503` if busy.
- **CUDA OOM:** Caught and mapped to HTTP `503` with explicit error detail; server-side traceback logged under `factindic.api`.
- **Shutdown:** FastAPI `lifespan` calls `runtime.unload()` cleanly on exit.

## 3. Troubleshooting
- **VRAM Contention on 6 GB GPUs:** Ensure `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is set and `POST /api/unload` is called if freeing VRAM for another workload.
- **Offline Failures:** When `FACTINDIC_OFFLINE=true`, ensure both pinned revisions exist in the local HuggingFace cache (`HF_HOME`).
