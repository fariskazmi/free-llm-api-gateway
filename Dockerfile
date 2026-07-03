FROM python:3.12-slim AS base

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

# ---- test stage -------------------------------------------------------
# Adds the [dev] extra (pytest/pytest-asyncio/ruff/openai) + the test suite
# on top of the exact same installed `llm_gateway` package as the runtime
# image below -- the severance proof (Task G3) builds THIS target
# (`docker build --target test`), never a separate ad-hoc image, so "the
# suite is green" and "the package installs standalone" are the same build.
# Not the default target (see the final stage below), so it never bloats the
# production image or its build cache.
FROM base AS test
RUN pip install '.[dev]'
COPY tests ./tests

# ---- runtime stage (default target) ------------------------------------
FROM base AS runtime
EXPOSE 8100
ENTRYPOINT ["/app/entrypoint.sh"]
# The service ASGI app (llm_gateway.service.app) lands in Task G2; the standalone
# compose stack (Task G5) provides/overrides the command as needed.
CMD ["uvicorn", "llm_gateway.service.app:app", "--host", "0.0.0.0", "--port", "8100"]
