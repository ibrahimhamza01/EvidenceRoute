# EvidenceRoute
An AI-powered SEC filing research system combining hybrid retrieval, RAG, AI agents, recursive reasoning, and adaptive routing to deliver evidence-grounded answers with verifiable citations.

## Documentation

Start with the [Code quick start](Code/README.md) for setup, the canonical 75-filing workflow, S3, demos and tests.

- [SEC ingestion](Code/docs/ingestion.md)
- [Hybrid retrieval](Code/docs/retrieval.md)
- [Standard RAG](Code/docs/standard-rag.md)
- [RLM-inspired research](Code/docs/rlm.md)
- [Question routing](Code/docs/routing.md)
- [Evaluation utilities](Code/docs/evaluation.md)

- [Research application and evidence inspector](Code/docs/research-application.md)
- [Deployment: Docker, CI/CD and GHCR images](Code/docs/deployment.md)
- [Architecture and CI/CD diagrams](Code/docs/architecture.md)

## Run with Docker

```bash
cp .env.example .env          # mock mode by default: no credentials, no paid calls
docker compose up --build     # Streamlit http://127.0.0.1:8501, API docs http://127.0.0.1:8000/docs
```

Mount the canonical corpus at `data/processed/full-v1/` (or set `ER_CORPUS_MODE=fixture` in `.env` to try it without the corpus). Index preparation, live Bedrock mode, persistence and the CI/CD pipeline are in the [deployment guide](Code/docs/deployment.md). Every push to `main` runs offline tests, Docker builds and container smoke tests, then publishes the validated images to GHCR. Continuous Deployment and hosted deployment (requirement L3) are not implemented.
