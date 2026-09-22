FROM python:3.11-slim
WORKDIR /app
RUN pip install --no-cache-dir uv==0.12.17
COPY pyproject.toml uv.lock ./
COPY src ./src
RUN uv sync --frozen --extra backend --no-dev
COPY apps/api ./apps/api
COPY apps/__init__.py ./apps/__init__.py
COPY scripts/fetch_bundle.py ./scripts/fetch_bundle.py
ARG ARTIFACT_URL
ARG ARTIFACT_SHA256
RUN .venv/bin/python scripts/fetch_bundle.py --url "$ARTIFACT_URL" --sha256 "$ARTIFACT_SHA256" --output /app/artifacts/deployed
RUN useradd --create-home appuser && chown -R appuser:appuser /app
USER appuser
ENV ARTIFACT_DIR=/app/artifacts/deployed PYTHONUNBUFFERED=1 PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "exec .venv/bin/uvicorn apps.api.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --log-config /app/apps/api/logging.json"]
