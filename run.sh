#!/usr/bin/env bash
# Kurulum (ilk sefer), gerekirse eğitim, ardından arayüz: http://localhost:8010
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -x .venv/bin/python ]; then
  if command -v uv >/dev/null; then
    uv venv --python 3.12 .venv
    uv pip install --python .venv/bin/python -r requirements.txt
  else
    python3 -m venv .venv
    .venv/bin/pip install -r requirements.txt
  fi
fi

[ -f artifacts/model.keras ] || .venv/bin/python -m cifar.train
exec .venv/bin/python -m uvicorn app.server:app --port "${PORT:-8010}"
