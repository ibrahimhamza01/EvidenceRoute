# Architecture (Issue #35)

This page shows the system as implemented: two local containers started with Docker Compose, plus the CI/CD workflow. Nothing is hosted in the cloud, and nothing is deployed automatically (see [deployment](deployment.md)).

## Application architecture

```mermaid
flowchart LR
    user([Browser on 127.0.0.1])

    subgraph compose["Docker Compose (one machine)"]
        direction LR
        subgraph fe["frontend container"]
            ui["Streamlit UI<br/>Code/app :8501"]
        end
        subgraph be["backend container"]
            api["FastAPI<br/>evidenceroute.api :8000<br/>/health /ready /api/v1/..."]
            jobs["Job manager<br/>background jobs, in memory,<br/>1 Uvicorn worker"]
            router["Question router<br/>TF-IDF + LogReg (#18, #24)<br/>or manual strategy"]
            rag["Standard RAG (#15)"]
            agentic["Agentic RAG, LangGraph (#15)"]
            rlm["RLM-inspired research (#16)<br/>Code/scripts/rlm.py"]
            verify["Claim verification (#30)"]
            retrieval["Hybrid retrieval (#4, #17)<br/>BM25 + bge-small embeddings,<br/>RRF, bge cross-encoder rerank"]
            qdrant[("Local Qdrant<br/>(embedded, on disk)")]
        end
    end

    subgraph storage["Persistent storage on the host"]
        corpus[("Canonical Parquet corpus<br/>data/processed/full-v1 (read-only)")]
        indexes[("Indexes<br/>data/indexes/full-v1")]
        runs[("RLM runs<br/>.rlm-runs/")]
        cache[("Model cache<br/>volume model-cache")]
    end

    bedrock["Claude Sonnet 4.5<br/>AWS Bedrock (live mode only)"]

    user --> ui
    ui -- "HTTP JSON (Compose network)" --> api
    api --> jobs --> router
    router -- simple --> rag
    router -- multi_source --> agentic
    router -- "corpus_wide (confirmed)" --> rlm
    rag --> retrieval
    agentic --> retrieval
    rlm --> retrieval
    retrieval --> qdrant
    api -- "evidence lookup" --> corpus
    jobs --> verify
    retrieval --> corpus
    qdrant --- indexes
    rlm --- runs
    retrieval --- cache
    rag -. "ER_PROVIDER=claude" .-> bedrock
    agentic -.-> bedrock
    rlm -.-> bedrock
    verify -.-> bedrock
```

In mock mode (the default) every dotted Bedrock call is replaced by an offline mock LLM, and no credentials are needed.

## CI/CD workflow

```mermaid
flowchart LR
    trigger["Pull request to main<br/>push to main<br/>manual run"]
    tests["Offline tests<br/>pytest, Python 3.12,<br/>skips reported"]
    build["Docker builds<br/>lint, build backend + frontend,<br/>image content checks"]
    smoke["Container smoke tests<br/>compose up in fixture mode,<br/>mock research, evidence,<br/>verification, shutdown"]
    gate{"push to main<br/>and all passed?"}
    publish["Publish to GHCR<br/>evidenceroute-backend<br/>evidenceroute-frontend<br/>tags sha-xxxxxxx, latest"]
    stop["Stop: no publish<br/>(pull requests never publish)"]

    trigger --> tests
    trigger --> build
    build -- "saved images (artifact)" --> smoke
    tests --> gate
    smoke --> gate
    gate -- yes --> publish
    gate -- no --> stop
```

The published images are the exact images the smoke tests ran. There is no deployment step after publishing.
