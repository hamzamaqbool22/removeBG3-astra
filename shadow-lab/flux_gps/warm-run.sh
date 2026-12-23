#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
exec .venv-gps/bin/python -u shadow-lab/flux_gps/run.py --persistent "$@"
