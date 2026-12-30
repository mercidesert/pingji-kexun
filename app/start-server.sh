#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${PINGPONG_PROJECT:?Set PINGPONG_PROJECT to the existing merged pingpang directory}"
exec "${APP_PYTHON:-python3}" app.py --host 127.0.0.1 --port "${APP_PORT:-8765}" --project "$PINGPONG_PROJECT" --algorithm-python "${PINGPONG_PYTHON:-python3}" "$@"
