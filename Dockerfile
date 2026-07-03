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

# Self-migrating entrypoint for EVERY image built from this file — both the
# `runtime` image and the `test` image the compose dev-override runs as the LIVE
# gateway (docker-compose.dev.yml sets `build.target: test`). It applies
# `alembic upgrade head` unless RUN_MIGRATIONS=false, then exec's the command.
# Defining it on `base` (not just `runtime`) is what guarantees a test-target
# gateway container still migrates its schema on boot instead of starting uvicorn
# against an empty database. For a pure `pytest` run pass RUN_MIGRATIONS=false to
# make it a transparent passthrough.
ENTRYPOINT ["/app/entrypoint.sh"]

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
# ENTRYPOINT (alembic upgrade head → exec CMD) is inherited from `base`. The
# standalone compose stack (Task G5) may override this command as needed.
CMD ["uvicorn", "llm_gateway.service.app:app", "--host", "0.0.0.0", "--port", "8100"]
