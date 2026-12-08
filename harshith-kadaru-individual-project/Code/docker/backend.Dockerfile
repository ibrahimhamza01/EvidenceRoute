# syntax=docker/dockerfile:1
# EvidenceRoute backend: FastAPI API + research engine (Issue #35).
#
# The image keeps the repository-relative layout (/app/Code/..., /app/data/...) that RLM
# and the default LogReg router rely on. The SEC corpus, retrieval indexes, trained models,
# model caches, RLM runs and credentials are NOT in the image; docker-compose.yml mounts them.
FROM python:3.12-slim

ARG APP_UID=1000
ARG APP_GID=1000

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/Code/src \
    HF_HOME=/home/app/.cache/huggingface \
    ER_PROVIDER=mock \
    ER_CORPUS_MODE=canonical

WORKDIR /app

# CPU-only PyTorch first, so sentence-transformers does not pull multi-GB CUDA wheels.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch
COPY Code/requirements.txt Code/requirements.txt
RUN pip install -r Code/requirements.txt

# Runtime user and the writable locations it needs (volumes mounted here keep these owners
# when they are named volumes; see Code/docs/deployment.md for bind mounts on Linux).
RUN groupadd --gid "${APP_GID}" app \
 && useradd --uid "${APP_UID}" --gid app --create-home app \
 && mkdir -p /app/data/processed/full-v1 /app/data/indexes/full-v1 /app/data/models \
             /app/.rlm-runs /home/app/.cache/huggingface \
 && chown -R app:app /app /home/app

COPY --chown=app:app Code/src Code/src
COPY --chown=app:app Code/scripts Code/scripts
COPY --chown=app:app Code/examples Code/examples
COPY --chown=app:app Code/tests/fixtures Code/tests/fixtures
COPY --chown=app:app data/benchmark data/benchmark
COPY --chown=app:app data/companies.csv data/filings_manifest.csv data/
COPY --chown=app:app docker/prepare-indexes.sh docker/prepare-indexes.sh

USER app
EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

# One worker: research jobs live in process memory (Issue #34).
CMD ["python", "-m", "uvicorn", "evidenceroute.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
