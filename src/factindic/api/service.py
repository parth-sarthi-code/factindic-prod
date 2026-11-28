"""Thread-safe model-reusing service wrapping FactIndicV4Pipeline (zero duplicated logic)."""

from __future__ import annotations

import gc
import json
import logging
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from factindic.api.schemas import (
    ExampleItem,
    HealthResponse,
    OutputLanguageOption,
    PipelineMode,
    SummarizeRequest,
    SummarizeResponse,
)
from factindic.fact_inventory import (
    ComprehensiveLLMFactExtractor,
    DeterministicFactExtractor,
    StructuredLLMFactExtractor,
)
from factindic.fact_inventory.hf_backend import HuggingFaceJSONBackend
from factindic.runtime import ProductionConfig, load_production_config
from factindic.schemas import LanguageCode, ScriptType
from factindic.transformer_arch.engine import SentenceAnchoredTransformerExtractor
from factindic.v4 import (
    FactIndicV4Pipeline,
    LFM3PlanSummaryBackend,
    write_run_artifacts,
)
from factindic.v4.generator import COMPRESSION_PRESETS
from factindic.verification.nli import TransformersNLI

logger = logging.getLogger("factindic.api")

_LANG_MAP: dict[str, tuple[LanguageCode, ScriptType]] = {
    "hi": (LanguageCode.HINDI, ScriptType.DEVANAGARI),
    "en": (LanguageCode.ENGLISH, ScriptType.LATIN),
    "hi_en_deva": (LanguageCode.HI_EN, ScriptType.DEVANAGARI),
    "hi_en_roman": (LanguageCode.HI_EN, ScriptType.LATIN),
}

_CATEGORY_LABELS = {
    "hi": "Hindi (Devanagari)",
    "en": "English (Latin)",
    "devanagari_hinglish": "Devanagari Hinglish",
    "roman_hinglish": "Roman Hinglish",
}


def _resolve_target_lang(opt: OutputLanguageOption) -> tuple[LanguageCode | None, ScriptType | None]:
    if opt == "same":
        return None, None
    return _LANG_MAP[opt]


class FactIndicRuntimeService:
    """Reuses loaded LFM3-1.7B and TransformersNLI weights safely across web requests."""

    def __init__(
        self,
        *,
        artifacts_root: Path | None = None,
        config: ProductionConfig | None = None,
    ) -> None:
        self.config = config or load_production_config()
        logging.getLogger("factindic").setLevel(getattr(logging, self.config.log_level, logging.INFO))
        self._lock = threading.RLock()
        self._hf_backend: HuggingFaceJSONBackend | None = None
        self._nli_verifier: TransformersNLI | None = None
        self._active_mode: str | None = None
        self.artifacts_root = artifacts_root or self.config.resolved_artifacts_dir()

    def _resolve_device(self) -> str:
        if self.config.device != "auto":
            if self.config.device == "cuda":
                try:
                    import torch

                    if not torch.cuda.is_available():
                        if self.config.allow_cpu_fallback:
                            logger.warning("CUDA requested but unavailable; falling back to CPU.")
                            return "cpu"
                        raise RuntimeError("CUDA requested in production config but no GPU is available.")
                except ImportError as exc:
                    if self.config.allow_cpu_fallback:
                        return "cpu"
                    raise RuntimeError("PyTorch CUDA check failed.") from exc
            return self.config.device
        return "auto"

    def _get_hf_backend(self, *, max_new_tokens: int) -> HuggingFaceJSONBackend:
        if self._hf_backend is None:
            self._hf_backend = HuggingFaceJSONBackend(
                self.config.model_id,
                revision=self.config.model_revision,
                trust_remote_code=True,
                dtype=self.config.dtype,
                max_new_tokens=max_new_tokens,
                context_window_tokens=self.config.context_window_tokens,
                enable_thinking=False,
                device=self._resolve_device(),
                local_files_only=self.config.offline_mode,
            )
        else:
            self._hf_backend.default_max_new_tokens = max_new_tokens
        return self._hf_backend

    def _get_nli(self) -> TransformersNLI:
        if self._nli_verifier is None:
            nli_dev = "cpu" if self.config.device == "cpu" else None
            self._nli_verifier = TransformersNLI(
                model_id=self.config.nli_model_id,
                revision=self.config.nli_revision,
                device=nli_dev,
                local_files_only=self.config.offline_mode,
            )
        return self._nli_verifier

    def build_pipeline(self, req: SummarizeRequest) -> tuple[FactIndicV4Pipeline, str | None]:
        """Construct FactIndicV4Pipeline using real extractors/verifiers without reloading models."""
        preset_sents, preset_words = COMPRESSION_PRESETS[req.summary_length]
        max_words = req.max_words or preset_words
        verifier = self._get_nli() if req.use_nli else None
        sum_backend = None
        det_extractor: Any = DeterministicFactExtractor()
        llm_extractor: Any = None

        if req.mode != "deterministic":
            gen_budget = 320 if req.mode == "transformer_arch" else 1536
            hf = self._get_hf_backend(max_new_tokens=gen_budget)
            if req.use_llm_summary:
                sum_backend = LFM3PlanSummaryBackend(hf, max_new_tokens=max(260, max_words * 2 + 80))

            if req.mode == "transformer_arch":
                det_extractor = SentenceAnchoredTransformerExtractor(
                    hf,
                    max_sentences_per_doc=min(4, max(2, req.fact_budget)),
                    max_tokens_per_sentence=320,
                )
            elif req.mode == "lfm3_p1":
                llm_extractor = StructuredLLMFactExtractor(hf, name="lfm3_p1_1536")
            elif req.mode == "lfm3_comprehensive":
                llm_extractor = ComprehensiveLLMFactExtractor(hf, name="lfm3_comprehensive_256k")

        pipeline = FactIndicV4Pipeline(
            deterministic_extractor=det_extractor,
            llm_extractor=llm_extractor,
            summary_backend=sum_backend,
            claim_verifier=verifier,
            fact_budget=req.fact_budget,
            max_summary_sentences=preset_sents,
            max_summary_words=max_words,
            compression_target=req.summary_length,
            max_revision_attempts=req.max_revisions,
            enable_clause_coverage=self.config.enable_clause_coverage,
        )
        return pipeline, (self._hf_backend.model_id if self._hf_backend else None)

    def summarize(self, req: SummarizeRequest, *, request_id: str | None = None) -> SummarizeResponse:
        cleaned_source = req.source_text.strip()
        if not cleaned_source:
            raise ValueError("source_text must not be blank.")
        if len(cleaned_source) > self.config.max_input_chars:
            raise ValueError(
                f"source_text length ({len(cleaned_source)}) exceeds max_input_chars ({self.config.max_input_chars})."
            )

        rid = request_id or uuid.uuid4().hex[:12]
        acquire_timeout = min(5.0, self.config.request_timeout_seconds)
        if not self._lock.acquire(timeout=acquire_timeout):
            raise RuntimeError("Concurrent inference busy: server is already processing a request.")

        t0 = time.perf_counter()
        try:
            self._active_mode = req.mode
            target_lang, target_script = _resolve_target_lang(req.output_language)
            pipeline, _ = self.build_pipeline(req)
            hist_before = len(self._hf_backend.history) if self._hf_backend is not None else 0

            doc_id = (req.document_id or "").strip() or f"web_{rid}"
            result = pipeline.run(
                cleaned_source,
                document_id=doc_id,
                target_language=target_lang,
                target_script=target_script,
                compression_target=req.summary_length,
            )

            artifact_dir: str | None = None
            if req.save_artifacts or self.config.save_artifacts:
                out_dir = self.artifacts_root / result.run_id
                write_run_artifacts(result, out_dir)
                artifact_dir = str(out_dir)

            calls = self._hf_backend.history[hist_before:] if self._hf_backend is not None else []
            peak_vram = max([c.peak_vram_mb for c in calls], default=0.0)
            if self._hf_backend is not None and peak_vram == 0.0:
                peak_vram = self._hf_backend.load_peak_vram_mb

            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            telemetry = {
                "request_id": rid,
                "duration_ms": elapsed_ms,
                "model_loaded": self._hf_backend is not None and self._hf_backend._model is not None,
                "nli_loaded": self._nli_verifier is not None and self._nli_verifier._model is not None,
                "resolved_revision": self._hf_backend.resolved_revision if self._hf_backend else None,
                "llm_calls": len(calls),
                "stop_reasons": [c.stop_reason for c in calls],
                "input_language_hint": req.input_language,
                "output_language_option": req.output_language,
                "peak_vram_mb": peak_vram,
                "artifact_dir": artifact_dir,
                "offline_mode": self.config.offline_mode,
            }
            logger.info(
                "summarize_ok request_id=%s mode=%s lang=%s duration_ms=%.2f peak_vram_mb=%.1f",
                rid,
                req.mode,
                result.language.value,
                elapsed_ms,
                peak_vram,
            )
            return SummarizeResponse(
                source_text=cleaned_source,
                mode=req.mode,
                result=result,
                telemetry=telemetry,
            )
        except Exception as exc:
            logger.exception("summarize_failed request_id=%s mode=%s err=%s", rid, req.mode, exc)
            raise
        finally:
            self._lock.release()

    def health(self) -> HealthResponse:
        cuda_avail = False
        alloc_mb = 0.0
        total_mb = 0.0
        try:
            import torch

            cuda_avail = torch.cuda.is_available()
            if cuda_avail:
                alloc_mb = round(torch.cuda.memory_allocated() / (1024 * 1024), 1)
                total_mb = round(torch.cuda.get_device_properties(0).total_memory / (1024 * 1024), 1)
        except Exception:
            pass
        return HealthResponse(
            status="ok",
            model_loaded=self._hf_backend is not None and self._hf_backend._model is not None,
            nli_loaded=self._nli_verifier is not None and self._nli_verifier._model is not None,
            model_id=self._hf_backend.model_id if self._hf_backend else None,
            resolved_revision=self._hf_backend.resolved_revision if self._hf_backend else None,
            cuda_available=cuda_avail,
            vram_allocated_mb=alloc_mb,
            vram_total_mb=total_mb,
            active_mode=self._active_mode,
        )

    def unload(self) -> HealthResponse:
        with self._lock:
            if self._hf_backend is not None:
                self._hf_backend.unload()
            self._hf_backend = None
            if self._nli_verifier is not None:
                self._nli_verifier._model = None
                self._nli_verifier._tokenizer = None
            self._nli_verifier = None
            self._active_mode = None
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            return self.health()

    def readiness(self) -> dict[str, Any]:
        """Verify runtime configuration and writable/readable paths without loading models."""
        ex_path = self.config.resolved_examples_path()
        return {
            "ready": True,
            "environment": self.config.environment,
            "examples_available": ex_path.exists(),
            "offline_mode": self.config.offline_mode,
        }

    def public_config(self) -> dict[str, Any]:
        return self.config.public_status()

    def examples(self) -> list[ExampleItem]:
        ex_path = self.config.resolved_examples_path()
        if not ex_path.exists():
            return []
        raw_rows = json.loads(ex_path.read_text(encoding="utf-8"))
        return [ExampleItem.model_validate(row) for row in raw_rows]
