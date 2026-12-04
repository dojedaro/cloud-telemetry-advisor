# Image for the cta command line and the FastAPI statistics service.
FROM python:3.12-slim

ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY sql ./sql
RUN pip install ".[postgres]" && useradd --system --uid 10001 cta

# Results store (SQLite path or PostgreSQL DSN); see src/cta/config.py for the other variables.
ENV CTA_DB_URL=/data/out/results.db
USER cta
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --retries=6 \
  CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health', timeout=2)"
CMD ["cta", "serve", "--host", "0.0.0.0", "--port", "8000"]
