#!/bin/bash
# Container entrypoint: apply DB migrations (unless disabled) then exec the CMD.
set -euo pipefail

if [ "${RUN_MIGRATIONS:-true}" != "false" ]; then
  echo "[entrypoint] applying migrations: alembic upgrade head"
  alembic upgrade head
else
  echo "[entrypoint] RUN_MIGRATIONS=false — skipping migrations"
fi

exec "$@"
