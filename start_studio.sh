#!/bin/bash
set -euo pipefail
cd /Users/watson/ShortVideoStudio
export PATH="/Users/watson/.local/bin:/usr/local/bin:/usr/bin:/bin"
export STUDIO_HOST="${STUDIO_HOST:-0.0.0.0}"
export STUDIO_PORT="${STUDIO_PORT:-8765}"
exec /Users/watson/ShortVideoStudio/.venv/bin/uvicorn app.main:app \
  --host "$STUDIO_HOST" \
  --port "$STUDIO_PORT" \
  --proxy-headers \
  --forwarded-allow-ips="*"
