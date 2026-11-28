"""FastAPI backend + Gruvbox Material Dark frontend integration tests."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from factindic.api.app import create_app
from factindic.api.service import FactIndicRuntimeService


def test_web_frontend_assets_and_gruvbox_palette_served():
    app = create_app(FactIndicRuntimeService())
    with TestClient(app) as client:
        r_index = client.get("/")
        assert r_index.status_code == 200
        assert "FactIndic" in r_index.text
        assert "/assets/styles.css" in r_index.text
        assert "/assets/app.js" in r_index.text

        r_css = client.get("/assets/styles.css")
        assert r_css.status_code == 200
        # Verify authentic Gruvbox Material Dark ground token is present
        assert "#282828" in r_css.text

        r_js = client.get("/assets/app.js")
        assert r_js.status_code == 200
        assert "/api/summarize" in r_js.text


def test_health_examples_and_unload_endpoints():
    service = FactIndicRuntimeService()
    app = create_app(service)
    with TestClient(app) as client:
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        h = r_health.json()
        assert h["status"] == "ok"
        assert h["model_loaded"] is False

        r_ex = client.get("/api/examples")
        assert r_ex.status_code == 200
        examples = r_ex.json()
        assert len(examples) == 4
        assert {e["category"] for e in examples} == {
            "hi",
            "en",
            "devanagari_hinglish",
            "roman_hinglish",
        }

        r_unload = client.post("/api/unload")
        assert r_unload.status_code == 200
        assert r_unload.json()["model_loaded"] is False


def test_summarize_deterministic_e2e_and_artifact_persistence(tmp_path: Path):
    service = FactIndicRuntimeService(artifacts_root=tmp_path)
    app = create_app(service)
    src = (
        "Ch Supt Jon McAdam said officers detained a suspect in Leicester at 07:00 GMT. "
        "Authorities seized ₹25 crore during the operation."
    )
    with TestClient(app) as client:
        resp = client.post(
            "/api/summarize",
            json={
                "source_text": src,
                "document_id": "web_test_en",
                "mode": "deterministic",
                "summary_length": "concise",
                "fact_budget": 4,
                "max_revisions": 2,
                "use_nli": False,
                "use_llm_summary": False,
                "save_artifacts": True,
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["source_text"] == src
        assert data["mode"] == "deterministic"
        res = data["result"]
        assert res["document_id"] == "web_test_en"
        assert res["language"] == "en"
        assert res["revision_outcome"]["final_text"]
        assert res["normalized_inventory"]["facts"]
        assert res["revision_outcome"]["final_verification"]["claim_results"][0]["trace_links"]

        art_dir = Path(data["telemetry"]["artifact_dir"])
        assert art_dir.exists()
        for fname in ("summary.md", "facts.json", "coverage.json", "verification.json", "run_metadata.json"):
            assert (art_dir / fname).exists(), f"Missing web artifact {fname}"


def test_summarize_validates_empty_input_and_maps_oom_cleanly():
    class _OOMService(FactIndicRuntimeService):
        def summarize(self, req):  # type: ignore[override]
            raise RuntimeError("CUDA out of memory during generation")

    app_real = create_app(FactIndicRuntimeService())
    with TestClient(app_real) as client:
        r_bad = client.post("/api/summarize", json={"source_text": ""})
        assert r_bad.status_code == 422

    app_oom = create_app(_OOMService())
    with TestClient(app_oom) as client:
        r_oom = client.post("/api/summarize", json={"source_text": "Test sentence."})
        assert r_oom.status_code == 503
        assert "out of memory" in r_oom.json()["detail"].lower()
