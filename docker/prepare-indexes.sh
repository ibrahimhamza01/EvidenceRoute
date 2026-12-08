#!/usr/bin/env sh
# Build or reuse both dense retrieval indexes inside the backend container (Issue #35).
# No paid model calls. Run with the backend stopped, so only one process opens local Qdrant:
#   docker compose stop backend
#   docker compose run --rm backend sh docker/prepare-indexes.sh
set -eu
cd /app

if [ ! -f data/processed/full-v1/chunks.parquet ]; then
  echo "Canonical corpus missing at data/processed/full-v1/ (mount it; see Code/docs/deployment.md)." >&2
  exit 1
fi

echo "1/2 RLM index: data/indexes/full-v1 (python Code/scripts/rlm.py build-index)"
python Code/scripts/rlm.py build-index

echo "2/2 Standard/Agentic RAG index: model-specific subfolder of data/indexes/full-v1"
python - <<'PY'
from evidenceroute.research.retriever import build_research_retriever
from evidenceroute.retrieval import load_chunks

corpus = load_chunks("data/processed/full-v1/chunks.parquet")
build_research_retriever(corpus, "hybrid-rerank", index_dir="data/indexes/full-v1")
print("Application index ready (reranker weights cached).")
PY

echo "Done. Both indexes and model caches persist in their volumes."
