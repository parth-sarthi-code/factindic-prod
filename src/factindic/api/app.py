"""FastAPI application factory & routes for FactIndic."""

from __future__ import annotations

from contextlib import asynccontextmanager
import inspect
from pathlib import Path
import uuid

from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from factindic.api.schemas import ExampleItem, HealthResponse, SummarizeRequest, SummarizeResponse
from factindic.api.service import FactIndicRuntimeService

WEB_DIR = Path(__file__).resolve().parents[1] / "web"


def create_app(service: FactIndicRuntimeService | None = None) -> FastAPI:
    runtime = service or FactIndicRuntimeService()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            runtime.unload()

    api = FastAPI(
        title="FactIndic v4 API",
        description="Multilingual evidence-grounded factual summarization and verification.",
        version="0.4.0",
        lifespan=lifespan,
    )
    api.state.runtime = runtime

    @api.get("/api/health", response_model=HealthResponse)
    def get_health() -> HealthResponse:
        return runtime.health()

    @api.get("/api/ready")
    def get_ready() -> dict[str, object]:
        return runtime.readiness()

    @api.get("/api/config")
    def get_config() -> dict[str, object]:
        return runtime.public_config()

    @api.get("/api/examples", response_model=list[ExampleItem])
    def get_examples() -> list[ExampleItem]:
        return runtime.examples()

    @api.post("/api/summarize", response_model=SummarizeResponse)
    def post_summarize(req: SummarizeRequest, response: Response) -> SummarizeResponse:
        rid = uuid.uuid4().hex[:12]
        response.headers["X-Request-ID"] = rid
        try:
            if "request_id" in inspect.signature(runtime.summarize).parameters:
                return runtime.summarize(req, request_id=rid)
            return runtime.summarize(req)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            msg = str(exc)
            status = 503 if ("out of memory" in msg.lower() or "busy" in msg.lower()) else 500
            raise HTTPException(status_code=status, detail=msg) from exc

    @api.post("/api/unload", response_model=HealthResponse)
    def post_unload() -> HealthResponse:
        return runtime.unload()

    if WEB_DIR.exists():
        assets_dir = WEB_DIR / "assets"
        if assets_dir.exists():
            api.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @api.get("/", include_in_schema=False)
        def serve_index() -> FileResponse:
            return FileResponse(WEB_DIR / "index.html")

    return api


app = create_app()
