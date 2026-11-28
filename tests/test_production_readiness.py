"""Stage 4 Production Readiness, Generalization, API, and GPU Smoke Tests."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from factindic.api.app import create_app
from factindic.api.service import FactIndicRuntimeService
from factindic.fact_inventory.schema import ValidationStatus
from factindic.runtime import ConfigurationError, ProductionConfig, load_production_config
from factindic.v4 import FactIndicV4Pipeline, ingest_source, normalize_and_deduplicate
from factindic.v4.inventory import extract_source_inventory
from factindic.v4.reviser import revise_summary_conservatively
from factindic.v4.verifier import FactIndicV4Verifier

RUN_GPU = os.environ.get("FACTINDIC_RUN_GPU_TESTS", "").strip() == "1"


def test_production_config_validation_and_env_overrides(monkeypatch: pytest.MonkeyPatch):
    cfg = load_production_config()
    assert cfg.model_id == "LiquidAI/LFM3-1.7B"
    assert cfg.model_revision == "1da06bec6a81"
    assert cfg.nli_revision == "0a71e92a985b6e1ad1828cf67ce9c459639c1dca"
    assert cfg.public_status()["environment"] == "production"

    monkeypatch.setenv("FACTINDIC_OFFLINE", "invalid_bool")
    with pytest.raises(ConfigurationError):
        load_production_config()

    monkeypatch.delenv("FACTINDIC_OFFLINE")
    with pytest.raises(ValueError):
        ProductionConfig(model_revision="   ")


def test_no_sample_specific_hardcoding_or_eval_imports_in_production_src():
    src_root = Path(__file__).resolve().parents[1] / "src" / "factindic"
    forbidden_sample_tokens = ("Zomato", "Swiggy", "Sanjay Malhotra")
    for py_file in src_root.rglob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        for tok in forbidden_sample_tokens:
            assert tok not in text, f"Sample-specific token {tok!r} found in {py_file}"

    api_src = (src_root / "api" / "service.py").read_text(encoding="utf-8")
    assert "evaluation/datasets" not in api_src


def test_reviser_reasons_attribute_fix_for_multiclause_repair():
    src = (
        "Ek draft policy report ke mutabik, digital workers ko bhi health aur insurance benefits dene ka proposal hai, "
        "jo saal mein sirf 60 din kaam karte hain."
    )
    ing = ingest_source(src, document_id="rev_reasons_fix")
    raw, _, _ = extract_source_inventory(ing, enable_clause_segmentation=True)
    norm = normalize_and_deduplicate(raw)
    verifier = FactIndicV4Verifier()
    draft = (
        "Digital workers ko bhi health aur insurance benefits dene ka proposal hai, "
        "jo saal mein sirf 60 din kaam karte hain."
    )
    init_ver = verifier.verify(draft, ing, norm)
    outcome = revise_summary_conservatively(draft, init_ver, ing, norm, verifier, max_attempts=2)
    assert "60 din" in outcome.final_text
    assert outcome.final_verification.status_counts.get("contradicted", 0) == 0


def test_production_api_readiness_config_validation_and_error_handling(tmp_path: Path):
    cfg = ProductionConfig(max_input_chars=500, save_artifacts=False)
    service = FactIndicRuntimeService(artifacts_root=tmp_path, config=cfg)
    client = TestClient(create_app(service))

    r_ready = client.get("/api/ready")
    assert r_ready.status_code == 200
    assert r_ready.json()["ready"] is True

    r_cfg = client.get("/api/config")
    assert r_cfg.status_code == 200
    assert r_cfg.json()["model_revision"] == "1da06bec6a81"

    r_ex = client.get("/api/examples")
    assert r_ex.status_code == 200
    assert len(r_ex.json()) >= 3

    # Blank whitespace rejected cleanly
    r_blank = client.post("/api/summarize", json={"source_text": "   ", "mode": "deterministic", "use_nli": False})
    assert r_blank.status_code == 400

    # Oversized input rejected cleanly
    r_big = client.post("/api/summarize", json={"source_text": "word " * 150, "mode": "deterministic", "use_nli": False})
    assert r_big.status_code == 400

    # Real deterministic API inference returns X-Request-ID and traced telemetry
    r_ok = client.post(
        "/api/summarize",
        json={
            "source_text": "Acme Energy increased solar capacity by 18.5% to 420 MW in March 2026. Officials noted that grid upgrades depend on regional permits.",
            "mode": "deterministic",
            "use_nli": False,
            "use_llm_summary": False,
        },
    )
    assert r_ok.status_code == 200
    assert r_ok.headers.get("X-Request-ID")
    body = r_ok.json()
    assert body["telemetry"]["request_id"] == r_ok.headers["X-Request-ID"]
    assert "18.5%" in body["result"]["revision_outcome"]["final_text"]


def test_controlled_generalization_mutations():
    pipe = FactIndicV4Pipeline(fact_budget=6, enable_clause_coverage=True)

    # Mutation 1: novel names & numbers (no RBI/MPC/Zomato)
    doc_a = (
        "Northwind Rail expanded freight volume by 14.2% to 88 million tonnes in July 2026. "
        "However, winter schedule reliability will depend on track signaling upgrades."
    )
    res_a = pipe.run(doc_a, document_id="gen_a", compression_target="concise")
    assert "14.2%" in res_a.revision_outcome.final_text
    assert "depend" in res_a.revision_outcome.final_text.lower()

    # Mutation 2: swapped values + conflicting attributed statement + irrelevant filler
    doc_b = (
        "The annual conference featured three keynote panels on urban design. "
        "According to Meridian Audit, regional water reserves rose by 9% in August 2026. "
        "By contrast, Valley Farmers Union stated that reserves did not rise in August 2026."
    )
    res_b = pipe.run(doc_b, document_id="gen_b", compression_target="detailed")
    assert "9%" in res_b.revision_outcome.final_text
    assert res_b.revision_outcome.final_verification.status_counts.get("contradicted", 0) == 0


@pytest.mark.skipif(not RUN_GPU, reason="Set FACTINDIC_RUN_GPU_TESTS=1 to run live GPU production smoke test.")
def test_production_gpu_smoke_real_runtime(tmp_path: Path):
    cfg = load_production_config()
    cfg.save_artifacts = True
    service = FactIndicRuntimeService(artifacts_root=tmp_path, config=cfg)
    client = TestClient(create_app(service))

    resp = client.post(
        "/api/summarize",
        json={
            "source_text": (
                "Horizon Semiconductors increased its quarterly wafer output by 12.4% to 64,000 units in September 2026. "
                "Management noted that Phase 2 expansion will depend on municipal power approvals and equipment delivery."
            ),
            "mode": "transformer_arch",
            "summary_length": "concise",
            "fact_budget": 6,
            "use_nli": True,
            "use_llm_summary": True,
            "save_artifacts": True,
        },
    )
    assert resp.status_code == 200
    payload = resp.json()
    tel = payload["telemetry"]
    assert tel["model_loaded"] is True
    assert tel["nli_loaded"] is True
    assert tel["resolved_revision"]
    assert tel["peak_vram_mb"] > 0.0
    assert tel["artifact_dir"] is not None

    art_dir = Path(tel["artifact_dir"])
    for fname in ("clauses.json", "facts.json", "fact_relations.json", "coverage.json", "verification.json", "summary.md", "run_metadata.json"):
        assert (art_dir / fname).exists()

    facts = payload["result"]["normalized_inventory"]["facts"]
    assert any(f["validation_status"] == ValidationStatus.VALID.value for f in facts)
    final_sum = payload["result"]["revision_outcome"]["final_text"]
    assert "12.4%" in final_sum
    service.unload()
