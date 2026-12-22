#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
umask 077
mkdir -p .cache images outputs
exec 9>.cache/vehicle-service.lock
flock -n 9 || { echo "Vehicle service already running"; exit 0; }
if ! python3 -m venv --help >/dev/null 2>&1 || ! python3 -c 'import ensurepip' 2>/dev/null; then
  apt-get update
  apt-get install -y python3-venv
fi
export VEHICLE_PORT="${VEHICLE_PORT:-8000}"
export VEHICLE_HOST="${VEHICLE_HOST:-127.0.0.1}"
export VEHICLE_API_KEY=${VEHICLE_API_KEY:-}
if [[ "$VEHICLE_HOST" != 127.0.0.1 && ${#VEHICLE_API_KEY} -lt 32 ]]; then
  echo 'Set VEHICLE_API_KEY to a random 32+ character secret before enabling external access.'
  exit 1
fi
python3 - <<'PY'
import os,socket
with socket.socket() as s:
    s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
    s.bind((os.environ['VEHICLE_HOST'],int(os.environ['VEHICLE_PORT'])))
PY
export U2NET_HOME="$PWD/.cache/models"
export ORIGINAL_MODEL="${ORIGINAL_MODEL:-u2net}"
export GENERATED_MODEL="${GENERATED_MODEL:-u2net}"
fingerprint=$(sha256sum shadow-lab/{gps/{setup.sh,requirements.txt,download.py,enable_gpu.sh},flux_gps/{setup.sh,requirements.txt,api-requirements.txt,download_flux.py,common.py},deployment/setup.sh} | sha256sum)
if [[ ! -x .venv-gps/bin/python || ! -x .venv-flux/bin/python || ! -f .cache/gps-sdxl/ready.json || ! -f .cache/flux-klein-4b/ready.json || "$(cat .cache/vehicle-install 2>/dev/null || true)" != "$fingerprint" ]]; then
  echo "Preparing environments and weights"
  env -u VEHICLE_API_KEY bash shadow-lab/flux_gps/setup.sh
  echo "$fingerprint" > .cache/vehicle-install
fi
# Verify the actual configured CUDA segmentation sessions before advertising readiness.
env -u VEHICLE_API_KEY INFERENCE_DEVICE=cuda .venv-gps/bin/python - <<'PY'
import os,torch
from vehicle_pipeline.segmentation import Segmenter
for name in dict.fromkeys([os.environ['ORIGINAL_MODEL'],os.environ['GENERATED_MODEL']]):
    print(name,Segmenter(model=name,threads=4).providers, flush=True)
PY
exec .venv-gps/bin/python -u shadow-lab/vast/supervise.py
