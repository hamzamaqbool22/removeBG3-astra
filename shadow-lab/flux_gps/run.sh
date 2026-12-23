#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ ! -x .venv-gps/bin/python || ! -x .venv-flux/bin/python ]]; then
  echo 'Run bash shadow-lab/flux_gps/setup.sh first.' >&2
  exit 1
fi
exec .venv-gps/bin/python -u shadow-lab/flux_gps/run.py "$@"
