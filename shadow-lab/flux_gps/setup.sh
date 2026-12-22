#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ -f setup-gps.sh ]]; then
  bash setup-gps.sh
else
  cd ../..
  bash shadow-lab/deployment/setup.sh
fi
.venv-gps/bin/python -m pip install -r shadow-lab/flux_gps/api-requirements.txt
.venv-gps/bin/python -m pip check
PYTHON="${GPS_PYTHON:-.venv-gps/bin/python}"
"$PYTHON" -m venv .venv-flux
export PIP_NO_CACHE_DIR=1
.venv-flux/bin/python -m pip install --upgrade pip
.venv-flux/bin/python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
.venv-flux/bin/python -m pip install -r shadow-lab/flux_gps/requirements.txt
.venv-flux/bin/python -m pip check
.venv-flux/bin/python - <<'PY'
import torch
from diffusers import Flux2KleinPipeline
assert torch.cuda.is_available(), 'CUDA unavailable'
assert torch.cuda.is_bf16_supported(), 'Flux requires bfloat16 on this configuration'
print('Flux API import OK:', torch.cuda.get_device_name(0))
PY
.venv-flux/bin/python shadow-lab/flux_gps/download_flux.py
# Download segmentation weights before running the parallel workers.
INFERENCE_DEVICE=cpu .venv-gps/bin/python - <<'PY'
import os
from vehicle_pipeline.segmentation import Segmenter
print('Segmentation ready:', Segmenter(model=os.environ.get('ORIGINAL_MODEL', 'birefnet-general'),threads=2).providers)
PY
.venv-gps/bin/python -m unittest discover -s shadow-lab/flux_gps -p 'test_*.py'
.venv-gps/bin/python -m pip freeze > .cache/gps-environment.txt
.venv-flux/bin/python -m pip freeze > .cache/flux-environment.txt
printf '\nFlux + GPS setup complete. First test: bash run.sh --limit 1\n'
