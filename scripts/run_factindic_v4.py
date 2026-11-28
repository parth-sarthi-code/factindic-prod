#!/usr/bin/env python3
"""Runnable CLI entrypoint for the end-to-end FactIndic v4 pipeline (Stages A-H)."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any

from factindic.fact_inventory import ComprehensiveLLMFactExtractor, StructuredLLMFactExtractor
from factindic.fact_inventory.hf_backend import HuggingFaceJSONBackend
from factindic.ingestion.document import load_jsonl_documents
from factindic.schemas import LanguageCode, ScriptType
from factindic.transformer_arch import build_v4_transformer_pipeline
from factindic.v4 import FactIndicV4Pipeline, write_run_artifacts
from factindic.verification.nli import TransformersNLI

ROOT = Path(__file__).resolve().parent.parent
BENCH_PATH = ROOT / "evaluation/datasets/phase_b_source_fact_benchmark.jsonl"
DEFAULT_DEMO_OUT = ROOT / "evaluation/results/v4_pipeline_demo_outputs.json"

_LANG_MAP = {
    "hi": (LanguageCode.HINDI, ScriptType.DEVANAGARI),
    "en": (LanguageCode.ENGLISH, ScriptType.LATIN),
    "hi-en-deva": (LanguageCode.HI_EN, ScriptType.DEVANAGARI),
    "hi-en-roman": (LanguageCode.HI_EN, ScriptType.LATIN),
}


def _build_lfm3_extractor(
    mode: str = "comprehensive",
    *,
    context_budget: int = 262_144,
    gen_budget: int = 1536,
    device: str = "auto",
) -> tuple[ComprehensiveLLMFactExtractor | StructuredLLMFactExtractor, HuggingFaceJSONBackend]:
    backend = HuggingFaceJSONBackend(
        "LiquidAI/LFM3-1.7B",
        revision="1da06bec6a81",
        trust_remote_code=True,
        dtype="bfloat16",
        max_new_tokens=gen_budget,
        context_window_tokens=context_budget,
        enable_thinking=False,
        device=device,
    )
    if mode == "p1":
        return StructuredLLMFactExtractor(backend, name="lfm3_p1_1536"), backend
    return ComprehensiveLLMFactExtractor(backend, name="lfm3_comprehensive_256k"), backend


def _run_4lang_demo(
    pipeline: FactIndicV4Pipeline,
    out_path: Path,
    *,
    target_language: LanguageCode | None = None,
    target_script: ScriptType | None = None,
    artifacts_dir: Path | None = None,
) -> list[dict]:
    seen = set()
    examples = []
    for line in BENCH_PATH.open("r", encoding="utf-8"):
        if not line.strip():
            continue
        row = json.loads(line)
        cat = row["benchmark_category"]
        if cat not in seen:
            seen.add(cat)
            res = pipeline.run(
                row["source_text"],
                document_id=row["document_id"],
                target_language=target_language,
                target_script=target_script,
            )
            if artifacts_dir is not None:
                write_run_artifacts(res, artifacts_dir / row["document_id"])
            examples.append(
                {
                    "benchmark_category": cat,
                    "result": res.model_dump(mode="json"),
                }
            )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(examples, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return examples


def _cleanup_resources(backend: Any) -> None:
    if backend is not None:
        backend.unload()
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def main() -> int:
    parser = argparse.ArgumentParser(description="Run end-to-end FactIndic v4 pipeline.")
    parser.add_argument("--text", type=str, help="Raw multilingual source passage.")
    parser.add_argument("--jsonl", type=Path, help="Path to JSONL file of documents.")
    parser.add_argument("--limit", type=int, default=1, help="Max JSONL docs to process.")
    parser.add_argument("--use-transformer-arch", action="store_true", help="Use custom zero-training Transformer extractor & NLI pipeline.")
    parser.add_argument("--use-lfm3", action="store_true", help="Enable frozen LFM3 extractor.")
    parser.add_argument("--lfm3-mode", choices=["p1", "comprehensive"], default="comprehensive")
    parser.add_argument("--output-lang", choices=list(_LANG_MAP.keys()), default=None, help="Optional target summary language/script.")
    parser.add_argument("--summary-length", choices=["short", "concise", "detailed"], default="concise", help="Summary compression target.")
    parser.add_argument("--max-words", type=int, default=90, help="Target max summary words.")
    parser.add_argument("--context-budget", type=int, default=262_144, help="Max source context tokens.")
    parser.add_argument("--fact-budget", type=int, default=4, help="Stage D selected fact budget.")
    parser.add_argument("--gen-budget", type=int, default=320, help="Max new tokens per extraction step.")
    parser.add_argument("--max-revisions", type=int, default=2, help="Bounded Stage H revision attempts.")
    parser.add_argument("--no-nli", action="store_true", help="Disable TransformersNLI verifier (CPU/deterministic checks only).")
    parser.add_argument("--no-llm-summary", action="store_true", help="Use deterministic Stage E synthesizer instead of LFM3 prose synthesis.")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto", help="Execution device.")
    parser.add_argument("--artifacts-dir", type=Path, default=None, help="Directory to write summary.md, facts.json, coverage.json, verification.json, run_metadata.json.")
    parser.add_argument("--trace", action="store_true", help="Include compact stage status trace on stdout.")
    parser.add_argument("--demo-4langs", action="store_true", help="Run 1 doc per language/script.")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args()

    target_lang, target_script = _LANG_MAP[args.output_lang] if args.output_lang else (None, None)
    loaded_backend: HuggingFaceJSONBackend | None = None

    if args.use_transformer_arch:
        pipeline, loaded_backend = build_v4_transformer_pipeline(
            use_nli_verifier=not args.no_nli,
            max_sentences_per_doc=min(2, args.fact_budget),
            max_tokens_per_sentence=args.gen_budget,
            context_window_tokens=args.context_budget,
            device=args.device,
            use_llm_summarizer=not args.no_llm_summary,
            compression_target=args.summary_length,
            fact_budget=args.fact_budget,
            max_summary_words=args.max_words,
            max_revision_attempts=args.max_revisions,
        )
    else:
        llm_ext = None
        if args.use_lfm3:
            llm_ext, loaded_backend = _build_lfm3_extractor(
                args.lfm3_mode,
                context_budget=args.context_budget,
                gen_budget=args.gen_budget if args.gen_budget != 320 else 1536,
                device=args.device,
            )
        nli_verifier = None if args.no_nli else None  # Lightweight offline default unless --use-transformer-arch
        if args.use_lfm3 and not args.no_nli:
            nli_verifier = TransformersNLI(device="cpu" if args.device == "cpu" else None)
        pipeline = FactIndicV4Pipeline(
            llm_extractor=llm_ext,
            claim_verifier=nli_verifier,
            fact_budget=args.fact_budget,
            max_summary_words=args.max_words,
            compression_target=args.summary_length,
            max_revision_attempts=args.max_revisions,
        )

    try:
        if args.demo_4langs:
            out = args.out or DEFAULT_DEMO_OUT
            examples = _run_4lang_demo(
                pipeline,
                out,
                target_language=target_lang,
                target_script=target_script,
                artifacts_dir=args.artifacts_dir,
            )
            for ex in examples:
                r = ex["result"]
                trace_info = f" stages={r['stage_statuses']}" if args.trace else ""
                print(
                    f"[{ex['benchmark_category']}] doc={r['document_id']} "
                    f"facts={r['normalized_inventory']['deduplicated_fact_count']} "
                    f"comp={r['normalized_inventory']['completeness_status']} "
                    f"selected={len(r['coverage_plan']['selected_facts'])} "
                    f"ver={r['revision_outcome']['final_verification']['status_counts']} "
                    f"crit_cov={r['final_coverage']['critical_fact_coverage']} "
                    f"revs={r['revision_outcome']['revision_count']}{trace_info}"
                )
            print(f"Saved 4-language demo outputs -> {out}")
            return 0

        if args.text:
            res = pipeline.run(
                args.text,
                target_language=target_lang,
                target_script=target_script,
            )
            if args.artifacts_dir is not None:
                write_run_artifacts(res, args.artifacts_dir)
            payload = res.model_dump_json(indent=2)
            if args.out:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(payload + "\n", encoding="utf-8")
            else:
                print(payload if args.trace else res.revision_outcome.final_text)
            return 0

        if args.jsonl:
            docs = load_jsonl_documents(args.jsonl, limit=args.limit)
            results = []
            for d in docs:
                res = pipeline.run(
                    d,
                    target_language=target_lang,
                    target_script=target_script,
                )
                if args.artifacts_dir is not None:
                    write_run_artifacts(res, args.artifacts_dir / d.document_id)
                results.append(res.model_dump(mode="json"))
            payload = json.dumps(results, indent=2, ensure_ascii=False)
            if args.out:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(payload + "\n", encoding="utf-8")
            else:
                print(payload)
            return 0

        parser.error("Provide --text, --jsonl, or --demo-4langs.")
        return 2
    finally:
        _cleanup_resources(loaded_backend)


if __name__ == "__main__":
    raise SystemExit(main())
