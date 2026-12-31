# Python 3.12 slim matches the project venv and keeps the image lightweight.
FROM python:3.12-slim

# Avoid .pyc files and flush logs immediately (useful in container logs).
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MLFLOW_DISABLE_AGENT_HINT=1

WORKDIR /app

# libgomp1 is required at runtime by XGBoost on Debian slim images.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install dependencies first so Docker caches this layer when only src/ changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code and docs (see .dockerignore for excluded files).
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY README.md DECISIONS.md ./

# Run as a non-root user for basic container security hygiene.
RUN useradd --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

# Default entrypoint serves Person A's FastAPI app (src/api/main.py:app).
# Mount mlflow.db and mlruns at runtime (or pass MLFLOW_TRACKING_URI).
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
