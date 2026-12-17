FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app

WORKDIR /app

# Install pinned Python dependencies first for better layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code, synthetic policies, and tests
COPY agent/ ./agent/
COPY mcp_server/ ./mcp_server/
COPY policies/ ./policies/
COPY tests/ ./tests/
COPY main.py pytest.ini .env.example ./

# Run as a non-root user
RUN useradd --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /app

USER appuser

ENTRYPOINT ["python", "main.py"]
