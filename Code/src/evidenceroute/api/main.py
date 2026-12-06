"""EvidenceRoute REST API."""

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from evidenceroute.api.schemas import CorpusSummary
from evidenceroute.api.service import CorpusService
from evidenceroute.api.settings import AppSettings
from evidenceroute.schemas import Chunk


def create_app(settings: AppSettings | None = None):
    settings = settings or AppSettings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.corpus = None
        app.state.corpus_error = None

        try:
            app.state.corpus = CorpusService(settings)
        except Exception as exc:
            app.state.corpus_error = (
                f"Corpus unavailable: {type(exc).__name__}"
            )

        yield

    app = FastAPI(
        title="EvidenceRoute API",
        version="0.1.0",
        description="Grounded research over SEC filings.",
        lifespan=lifespan,
    )

    app.state.settings = settings

    def require_corpus():
        if app.state.corpus is None:
            raise HTTPException(
                status_code=503,
                detail=app.state.corpus_error,
            )
        return app.state.corpus

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/ready")
    def ready():
        available = app.state.corpus is not None

        return JSONResponse(
            status_code=503,
            content={
                "status": "not_ready",
                "corpus_ready": available,
                "research_ready": False,
                "provider": settings.provider,
                "error": app.state.corpus_error
                    or "Research service not initialized",
            },
        )

    @app.get("/api/v1/corpus", response_model=CorpusSummary)
    def corpus_summary():
        return require_corpus().summary()

    @app.get("/api/v1/evidence/{chunk_id}", response_model=Chunk)
    def evidence(chunk_id: str):
        chunk = require_corpus().evidence(chunk_id)

        if chunk is None:
            raise HTTPException(
                status_code=404,
                detail="Unknown evidence chunk.",
            )

        return chunk

    return app


app = create_app()
