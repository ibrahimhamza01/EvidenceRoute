"""EvidenceRoute REST API."""

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from evidenceroute.api.schemas import (
    CorpusSummary, ResearchRequest, JobResponse,
)
from evidenceroute.api.research import ResearchService
from evidenceroute.api.jobs import JobManager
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

        app.state.jobs = None
        app.state.research_error = None

        if app.state.corpus is not None:
            try:
                app.state.jobs = JobManager(
                    ResearchService(settings)
                )
            except Exception as exc:
                app.state.research_error = (
                    f"Research unavailable: {type(exc).__name__}"
                )

        try:
            yield
        finally:
            if app.state.jobs is not None:
                app.state.jobs.close()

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
        available = app.state.jobs is not None

        return JSONResponse(
            status_code=200 if available else 503,
            content={
                "status": "ready" if available else "not_ready",
                "corpus_ready": app.state.corpus is not None,
                "research_ready": available,
                "provider": settings.provider,
                "strategies": (
                    app.state.jobs.service.available()
                    if available else {}
                ),
                "error": app.state.corpus_error
                    or app.state.research_error,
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

    def require_jobs():
        if app.state.jobs is None:
            raise HTTPException(503, "Research service unavailable.")
        return app.state.jobs

    def job_action(action, *args):
        try:
            return action(*args)
        except KeyError:
            raise HTTPException(404, "Unknown query ID.")
        except ValueError as exc:
            raise HTTPException(409, str(exc))
        except RuntimeError:
            raise HTTPException(503, "Research queue unavailable.")

    @app.post(
        "/api/v1/research",
        response_model=JobResponse,
        status_code=202,
    )
    def submit(request: ResearchRequest):
        return job_action(require_jobs().submit, request)

    @app.get(
        "/api/v1/research/{query_id}",
        response_model=JobResponse,
    )
    def get_job(query_id: str):
        return job_action(require_jobs().get, query_id)

    @app.post(
        "/api/v1/research/{query_id}/confirm",
        response_model=JobResponse,
    )
    def confirm(query_id: str):
        return job_action(require_jobs().confirm, query_id)

    @app.post(
        "/api/v1/research/{query_id}/cancel",
        response_model=JobResponse,
    )
    def cancel(query_id: str):
        return job_action(require_jobs().cancel, query_id)

    @app.post(
        "/api/v1/research/{query_id}/verify",
        response_model=JobResponse,
        status_code=202,
    )
    def verify(query_id: str):
        return job_action(
            require_jobs().verify,
            query_id,
            require_corpus(),
        )

    return app


app = create_app()
