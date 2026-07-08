#!/usr/bin/env bash
# Local development runner (no Docker). Creates a venv, installs deps, and serves.
set -euo pipefail
cd "$(dirname "$0")"

PY=${PYTHON:-python3}
if [ ! -d .venv ]; then
  "$PY" -m venv .venv
  .venv/bin/pip install --upgrade pip >/dev/null
  .venv/bin/pip install -r backend/requirements.txt
fi

export ZAPDOS_DATA_DIR="${ZAPDOS_DATA_DIR:-$PWD/data}"
echo "Serving on http://127.0.0.1:${PORT:-8000}  (data dir: $ZAPDOS_DATA_DIR)"
exec .venv/bin/uvicorn backend.app.main:app --host "${HOST:-127.0.0.1}" --port "${PORT:-8000}" --reload
