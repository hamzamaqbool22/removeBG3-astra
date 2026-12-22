#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -d shadow-lab/gps ]]; then cd ../..; fi
if [[ "$(uname -s)" != Linux ]]; then
  echo 'Run setup on your Vast.ai Linux GPU instance.' >&2
  exit 1
fi
PYTHON="${GPS_PYTHON:-}"
if [[ -z "$PYTHON" ]]; then
  for candidate in python3 python3.11 python3.12; do
    if command -v "$candidate" >/dev/null && "$candidate" -c 'import sys; assert (3,11) <= sys.version_info[:2] <= (3,12)' 2>/dev/null; then
      PYTHON="$candidate"
      break
    fi
  done
fi
if [[ -z "$PYTHON" ]]; then
  echo 'Python 3.11 or 3.12 is required. Choose a Vast template with one installed, or set GPS_PYTHON to its executable.' >&2
  exit 1
fi
command -v git >/dev/null || { echo 'Install git first: apt-get update && apt-get install -y git' >&2; exit 1; }
nvidia-smi
export GPS_PYTHON="$PYTHON"
export PIP_NO_CACHE_DIR=1
bash shadow-lab/gps/setup.sh
bash shadow-lab/gps/enable_gpu.sh
.venv-gps/bin/python -m unittest discover -s shadow-lab/gps -p 'test_*.py'
printf '\nSetup complete. Put photos in images/, then run: bash run.sh\n'
