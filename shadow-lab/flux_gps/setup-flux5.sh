#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
umask 077
dir=.cache/flux5
mkdir -p "$dir"
exec 8>"$dir/install.lock"
flock -n 8 || { echo "FLUX 3 setup is already running." >&2; exit 1; }
python="${GPS_PYTHON:-python3}"
"$python" -c 'import sys; assert (3,11) <= sys.version_info[:2] <= (3,12), "Use Python 3.11 or 3.12"'
if [[ ! -x .venv-gps/bin/python || ! -x .venv-flux/bin/python ]]; then
  echo 'Install the normal pipeline with bash shadow-lab/flux_gps/setup.sh first.' >&2
  exit 1
fi
echo 'FLUX 3 Image Klein requires access at https://huggingface.co/black-forest-labs/flux-3-image-klein'
unset PYTHONPATH VEHICLE_API_KEY
export PYTHONNOUSERSITE=1 HF_HUB_DOWNLOAD_TIMEOUT=120 HF_HUB_ETAG_TIMEOUT=30
# Use the existing Hub client for a small read-only access check.
token="${HF_TOKEN:-}"
unset HF_TOKEN
if [[ -z "$token" && -t 0 ]] && ! .venv-flux/bin/python -c 'from huggingface_hub import get_token; raise SystemExit(not bool(get_token()))'; then
  read -rsp 'Hugging Face read token (hidden, only for this setup): ' token
  echo
fi
HF_TOKEN="$token" .venv-flux/bin/python -u shadow-lab/flux_gps/flux5.py --check-access
echo 'Installing optional dependencies in .cache/flux5/venv'
"$python" -m venv "$dir/venv"
py="$dir/venv/bin/python"
export PIP_NO_CACHE_DIR=1
"$py" -m pip install --upgrade pip
"$py" -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
"$py" -m pip install -r shadow-lab/flux_gps/requirements-flux5.txt
"$py" -m pip check
HF_TOKEN="$token" "$py" -u shadow-lab/flux_gps/flux5.py
