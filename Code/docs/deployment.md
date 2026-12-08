# Deployment: Docker, CI/CD and reproducible local runs (Issue #35)

Related issues: #9, #15, #16, #17, #20, #24, #30, #34.

EvidenceRoute runs as two containers on one machine:

| Service | Image | Port (host) | Health |
| --- | --- | --- | --- |
| `backend` | FastAPI API + research engine (`docker/backend.Dockerfile`) | `127.0.0.1:8000` | `GET /health` (liveness), `GET /ready` (corpus and research readiness) |
| `frontend` | Streamlit interface (`docker/frontend.Dockerfile`) | `127.0.0.1:8501` | `GET /_stcore/health` |

The frontend reaches the backend at `http://backend:8000` on the Compose network. Both ports are published on `127.0.0.1` only, so paid research endpoints are never exposed to the network.

**Status of each delivery level**

| Level | Status |
| --- | --- |
| Continuous Integration (offline tests, Docker builds, container smoke tests on every PR and push to `main`) | Implemented in `.github/workflows/ci-cd.yml` |
| Continuous Delivery (validated images published to GHCR on pushes to `main`) | Implemented; see [GHCR images](#published-images-ghcr) for the first-run visibility step |
| Continuous Deployment (automatic deployment to a running environment) | **Not implemented.** Nothing is deployed automatically. |
| Hosted application (original tracker requirement **L3**) | **Deferred.** The application runs locally with Docker Compose only; publishing images to GHCR does not satisfy L3. |

The difference matters: Continuous Delivery means every commit on `main` produces tested, ready-to-run images; Continuous Deployment would also roll them out to a live server automatically. We do the first, not the second.

## Supported runtime

| Item | Version or requirement |
| --- | --- |
| Container Python | 3.12 (`python:3.12-slim`), CPU-only PyTorch |
| Docker | Docker Engine 25+ or Docker Desktop with Compose v2 (`docker compose`) |
| Host architecture | x86_64 and Apple Silicon (arm64). Images build natively on both. |
| Memory | 2 GB for fixture or mock mode. 6 to 8 GB for canonical hybrid retrieval and reranking; give Docker Desktop at least 8 GB. |
| Disk | Backend image 2.8 GB on disk (600 MB compressed), frontend image 0.8 GB (181 MB compressed), measured on Apple Silicon. Plus about 1.3 GB of model cache (embedder and reranker) and about 0.2 GB of indexes. The corpus is about 18 MB. |
| Local development without Docker | Python 3.11+ (see [Research application](research-application.md)); the team also uses 3.14. |

Dependencies come from `Code/requirements.txt` without upgrades. Only the frontend uses the smaller `docker/frontend-requirements.txt` (the same Streamlit and httpx ranges).

## What is in the images

The backend image keeps the repository layout that RLM (`Code/scripts/rlm.py`) and the default LogReg router depend on:

```
/app/
  Code/src/  Code/scripts/  Code/examples/  Code/requirements.txt
  Code/tests/fixtures/research_chunks.jsonl     # fixture mode (30 chunks)
  data/benchmark/questions.csv, gold_evidence.csv  data/companies.csv  data/filings_manifest.csv
  data/processed/full-v1/   <- mounted, read-only
  data/indexes/full-v1/     <- mounted, read/write
  data/models/              <- mounted, read-only
  .rlm-runs/                <- mounted, read/write
/home/app/.cache/huggingface  <- named volume "model-cache"
```

Not in any image: raw SEC filings, processed corpus files, Qdrant indexes, model weights or checkpoints, RLM runs, credentials, `.env` files, virtual environments and caches. `.dockerignore` is an allowlist, so anything not listed is excluded. CI checks the built backend image for Parquet, model-weight, `.pem` and `.env` files and fails if any are found. Both images run as a non-root `app` user (UID 1000) and define health checks.

## Persistent storage

| Container path | Host default (`.env`) | Access | Purpose |
| --- | --- | --- | --- |
| `/app/data/processed/full-v1` | `ER_CORPUS_DIR=./data/processed/full-v1` | read-only | Canonical corpus |
| `/app/data/indexes/full-v1` | `ER_INDEX_HOST_DIR=./data/indexes/full-v1` | read/write | RLM index (directly in `full-v1/`) and the RAG/Agentic index (in a model-specific subfolder). One mount keeps both existing layouts. |
| `/app/data/models` | `ER_MODELS_DIR=./data/models` | read-only | Optional trained routers (only for the transformer router) |
| `/app/.rlm-runs` | `ER_RLM_RUNS_DIR=./.rlm-runs` | read/write | RLM `report.json`, `trace.jsonl`, `console.txt` |
| `/home/app/.cache/huggingface` | named volume `model-cache` | read/write | SentenceTransformer and cross-encoder downloads |

The corpus is mounted read-only, so the container cannot change it and the #20 integrity hashes keep holding. Indexes, RLM runs and the model cache survive `docker compose down` and restarts (the model cache is lost only with `docker compose down --volumes`).

Claim verification in the application (#34) writes its ledger to a temporary directory per request and does not use a response cache, so there is no verification cache or ledger to persist; its spending cap is `ER_VERIFICATION_COST_CAP`. RLM verification records stay inside each RLM run in `.rlm-runs/`.

Research jobs are kept in backend memory and run on one Uvicorn worker. **They do not survive a backend restart**; finished RLM reports on disk do.

**Linux hosts.** Bind-mounted folders keep the host owner. The container user is UID 1000, so either run as a host user with UID 1000 (the default first user) or rebuild with your IDs: `docker compose build --build-arg APP_UID=$(id -u) --build-arg APP_GID=$(id -g)`. Docker Desktop on macOS and Windows handles this automatically.

## Configuration

Copy the example and edit it. `.env` is git-ignored; `.env.example` lists every setting with its default.

```bash
cp .env.example .env
```

| Setting | Default | Meaning |
| --- | --- | --- |
| `ER_PROVIDER` | `mock` | `mock` (offline, free) or `claude` (live Bedrock, paid). Live execution needs this set explicitly. |
| `ER_CORPUS_MODE` | `canonical` | `canonical` (mounted corpus) or `fixture` (30 bundled chunks, no corpus needed) |
| `ER_RETRIEVAL` | unset | `bm25`, `hybrid` or `hybrid-rerank`; unset means bm25 for mock and hybrid-rerank for claude |
| `ER_RLM_PRESET` | `standard` | RLM budget preset: `standard`, `corpus` or `large` |
| `ER_VERIFICATION_COST_CAP` | `0.10` | USD cap for one claim-verification request |
| `ER_BACKEND_PORT`, `ER_FRONTEND_PORT` | `8000`, `8501` | Host ports (bound to 127.0.0.1) |
| `ER_CORPUS_DIR`, `ER_INDEX_HOST_DIR`, `ER_MODELS_DIR`, `ER_RLM_RUNS_DIR` | see table above | Host storage |
| `CLAUDE_PROVIDER`, `BEDROCK_MODEL_ID` | `bedrock`, `us.anthropic.claude-sonnet-4-5-20250929-v1:0` | Agreed live provider; the application refuses other values |
| `BEDROCK_REGION`, `AWS_REGION`, `AWS_DEFAULT_REGION` | `us-east-1` | Bedrock region |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN` | unset | Credentials, read at run time from the shell or `.env` |
| `ER_BACKEND_IMAGE`, `ER_FRONTEND_IMAGE` | local tags | Set to GHCR images to run without building |

Research budgets for Standard and Agentic RAG use the #15 defaults inside the application (5 passages, 8 LLM calls, 32,000 tokens, 180 s; Agentic: 3 rounds, 24 tool calls). RLM uses its preset.

**Credentials.** Temporary keys from the AWS access portal ("Access keys", keys starting with `ASIA`) need all three values including `AWS_SESSION_TOKEN`; they expire after a few hours. Export them in the shell before `docker compose up`, or put them in `.env`. They are passed to the backend only at run time: never as build arguments, never copied into an image, and credential folders are excluded from the build context. Never commit `.env`, keys or tokens.

## Run it from a clean checkout

### 1. Clone and get the corpus

```bash
git clone https://github.com/ibrahimhamza01/EvidenceRoute.git
cd EvidenceRoute
mkdir -p data/processed/full-v1 data/indexes/full-v1 data/models .rlm-runs
```

Get the canonical corpus either from S3 or by regenerating it (see the [quick start](../README.md#download-process-and-validate)):

```bash
aws s3 sync 's3://dats-nlp/syedibrahim.hamza@gwu.edu/EvidenceRoute/processed/full-v1/' data/processed/full-v1/
```

Validate it against the frozen hashes (from the [quick start](../README.md#validated-hashes)):

```bash
shasum -a 256 data/processed/full-v1/{sections.parquet,chunks.parquet,dataset_manifest.json}
```

`sections.parquet` must be `4a703731...` and `chunks.parquet` must be `edc98caf...`. Skip this step entirely for fixture mode.

### 2. Configure and start (mock mode, no paid calls)

```bash
cp .env.example .env
docker compose up --build            # first build: about 2 minutes on a fast connection
```

- Streamlit: http://127.0.0.1:8501
- API documentation: http://127.0.0.1:8000/docs
- Readiness: `curl http://127.0.0.1:8000/ready`

Ask a question in Streamlit (for example "What was Apple's net sales in fiscal 2023?"), then open a citation in the evidence inspector. Mock answers prove the wiring, not answer quality. **Verify** on a mock answer runs the verifier offline (0 model calls).

To try it without the corpus, set `ER_CORPUS_MODE=fixture` in `.env` (30 NVIDIA, AMD and Microsoft FY2024 chunks).

### 3. Prepare the retrieval indexes (once; needed for live or hybrid runs)

RLM refuses to build a missing or stale index during a paid run, and Standard/Agentic RAG would otherwise build theirs inline on the first hybrid question. Build both up front, with the backend stopped so only one process opens the local Qdrant files:

```bash
docker compose stop backend
docker compose run --rm backend sh docker/prepare-indexes.sh
docker compose start backend
```

This runs `python Code/scripts/rlm.py build-index` and then the application's `build_research_retriever(..., "hybrid-rerank")`. It makes no paid calls, downloads the embedder (about 130 MB) and reranker (about 1.1 GB) into the `model-cache` volume, and takes 5 to 20 minutes on CPU the first time. Later runs reuse what is current. If you already built the indexes outside Docker in `data/indexes/full-v1`, they are reused as is.

Check RLM readiness without paid calls:

```bash
docker compose run --rm backend python Code/scripts/rlm.py check
```

### 4. Turn on live Bedrock execution (paid)

```bash
export AWS_ACCESS_KEY_ID=... AWS_SECRET_ACCESS_KEY=... AWS_SESSION_TOKEN=...   # from the access portal
ER_PROVIDER=claude docker compose up -d
```

or set `ER_PROVIDER=claude` and the keys in `.env`. `ER_RETRIEVAL` then defaults to `hybrid-rerank`. RLM runs still ask for confirmation in the interface before spending.

### 5. Stop, restart and check persistence

```bash
docker compose down          # stops both; keeps indexes, RLM runs and the model cache
docker compose up -d         # starts again without rebuilding or re-downloading
docker compose down --volumes   # also deletes the model cache volume
```

After a restart, the corpus hashes are unchanged (it is mounted read-only), `data/indexes/full-v1` and `.rlm-runs/` still hold their files, and no model is downloaded again. In-memory research jobs from before the restart are gone.

## Published images (GHCR)

Every push to `main` that passes all checks publishes:

- `ghcr.io/ibrahimhamza01/evidenceroute-backend:sha-<7-char commit>` and `:latest`
- `ghcr.io/ibrahimhamza01/evidenceroute-frontend:sha-<7-char commit>` and `:latest`

Run them without building:

```bash
ER_BACKEND_IMAGE=ghcr.io/ibrahimhamza01/evidenceroute-backend:latest \
ER_FRONTEND_IMAGE=ghcr.io/ibrahimhamza01/evidenceroute-frontend:latest \
docker compose up --no-build
```

New GHCR packages start **private**. After the first publish, the repository owner can make them public under GitHub, Packages, the package, Package settings, Change visibility. Until then, pulling needs `docker login ghcr.io` with a GitHub token that has `read:packages`. If the organization or repository settings block package publishing, the `publish` job fails and the images are not published; that is a permissions blocker, not a successful delivery.

## CI/CD workflow

`.github/workflows/ci-cd.yml` runs on pull requests to `main`, pushes to `main` and manual runs.

1. **Offline tests.** Python 3.12 with pip caching, CPU-only PyTorch, `Code/requirements.txt`, `PYTHONPATH=Code/src`, then `pytest Code/tests -rs`. `HF_HUB_OFFLINE=1` makes tests that need model weights skip instead of downloading. Tests that need the canonical corpus, private RLM archives, trained models or live providers skip with their reason; the job summary lists every skip. Failures fail the job; nothing is excluded.
2. **Docker builds.** `docker build --check` on both Dockerfiles, `docker compose config`, then both images built with GitHub Actions build caching. The backend image is checked for required paths, no corpus/model/secret files, and a non-root user. The exact images are saved as an artifact, because images do not carry over between jobs.
3. **Container smoke tests.** The saved images start with `docker compose up --wait` in fixture mode (mock LLMs, BM25, no credentials). Checks: backend health and readiness, frontend health and page, frontend-to-backend connectivity on the Compose network, offline research submission and status polling, citation fields, evidence lookup, mock verification with 0 model calls, automatic routing, and a clean `docker compose down`. These are fixture checks, not full-corpus validation.
4. **Publish to GHCR.** Runs only after jobs 1 to 3 pass, and only for pushes to `main`. It pushes the same saved images (no rebuild) using the built-in `GITHUB_TOKEN` with `packages: write`, a permission no pull-request job has.

Run the smoke tests locally against a running fixture deployment:

```bash
ER_CORPUS_MODE=fixture ER_RETRIEVAL=bm25 docker compose up -d --wait
ER_SMOKE_API_URL=http://127.0.0.1:8000 ER_SMOKE_FRONTEND_URL=http://127.0.0.1:8501 \
  PYTHONPATH=Code/src python -m pytest -v Code/tests/container_smoke
docker compose down
```

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| `/ready` returns 503 with "Corpus unavailable" | The corpus is not mounted. Check `ER_CORPUS_DIR`, or use `ER_CORPUS_MODE=fixture`. |
| RLM says the dense index is missing or stale | Run the index step above. |
| First hybrid question is very slow | The RAG/Agentic index or reranker was not prepared; run the index step. |
| Qdrant "already accessed by another instance" | Two processes opened the same index. Stop the backend before `docker compose run ... prepare-indexes.sh`. |
| `Permission denied` writing `.rlm-runs` or indexes (Linux) | Rebuild with your UID and GID (see Persistent storage). |
| `aws_authentication` or expired token in live mode | Temporary keys expired; copy fresh keys and restart the backend. |
| Backend killed while building indexes | Docker Desktop memory limit too low; raise it to 8 GB. |
| Port already in use | Change `ER_BACKEND_PORT` or `ER_FRONTEND_PORT` in `.env`. |

## Known limitations

- Hosted deployment (requirement L3) is deferred; this is a local Docker Compose deployment.
- No Continuous Deployment; CI/CD stops at publishing images.
- Research jobs are in memory on a single worker and are lost on backend restart.
- CI smoke tests use the 30-chunk fixture with mock LLMs; full-corpus and live Bedrock runs are validated manually.
- RLM does not receive the application's retrieval or budget settings; it uses its own presets (as in #24).
- Images are CPU-only; there is no GPU image.
- The two dense index layouts (RLM and RAG/Agentic) are kept as they are; merging them is out of scope.
