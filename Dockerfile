# Optional CPU-only Docker image for SPACECRAFT AI FastAPI backend.
# Not required for local development (use scripts/ps/start_backend.ps1 on Windows).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SPACECRAFT_DB_PATH=/app/data/spacecraft_ai.db \
    SPACECRAFT_REGISTRY_PATH=/app/artifacts/registry/registry.json \
    SPACECRAFT_MAX_CACHED_MODELS=2

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src/ ./src/

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir . && \
    useradd --create-home --shell /bin/bash appuser && \
    mkdir -p /app/data /app/artifacts && \
    chown -R appuser:appuser /app

USER appuser
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

CMD ["uvicorn", "spacecraft_ai.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
