# syntax=docker/dockerfile:1
# EvidenceRoute frontend: Streamlit research interface (Issue #35). Talks to the backend over HTTP only.
FROM python:3.12-slim

ARG APP_UID=1000
ARG APP_GID=1000

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    ER_API_URL=http://backend:8000 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app/Code/app

COPY docker/frontend-requirements.txt /tmp/frontend-requirements.txt
RUN pip install -r /tmp/frontend-requirements.txt \
 && groupadd --gid "${APP_GID}" app \
 && useradd --uid "${APP_UID}" --gid app --create-home app

COPY --chown=app:app Code/app /app/Code/app

USER app
EXPOSE 8501

HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4)"

CMD ["python", "-m", "streamlit", "run", "streamlit_app.py", "--server.address", "0.0.0.0", "--server.port", "8501", "--server.headless", "true"]
