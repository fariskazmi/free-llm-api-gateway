FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install the package + pinned deps first for better layer caching.
COPY pyproject.toml ./
COPY llm_gateway ./llm_gateway
RUN pip install .

# Migration runner (alembic reads gateway_settings.DATABASE_URL at runtime).
COPY alembic.ini entrypoint.sh ./
COPY alembic ./alembic
RUN chmod +x /app/entrypoint.sh

EXPOSE 8100
ENTRYPOINT ["/app/entrypoint.sh"]
# The service ASGI app (llm_gateway.service.app) lands in Task G2; the standalone
# compose stack (Task G5) provides/overrides the command as needed.
CMD ["uvicorn", "llm_gateway.service.app:app", "--host", "0.0.0.0", "--port", "8100"]
