#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
.venv-gps/bin/python shadow-lab/flux_gps/resident.py --status
exec .venv-gps/bin/python -m uvicorn backend:app --app-dir shadow-lab/flux_gps --host 127.0.0.1 --port 8000 --workers 1
