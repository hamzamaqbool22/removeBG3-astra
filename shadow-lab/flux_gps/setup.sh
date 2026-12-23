#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p .cache
PYTHON="${GPS_PYTHON:-python3}"
"$PYTHON" -c 'import sys; assert (3,11) <= sys.version_info[:2] <= (3,12), "Use Python 3.11 or 3.12"'
# Keep the existing environment name so installed Vast instances can upgrade in place.
"$PYTHON" -m venv .venv-gps
.venv-gps/bin/python -m pip install --upgrade pip
.venv-gps/bin/python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
.venv-gps/bin/python -m pip uninstall -y onnxruntime
.venv-gps/bin/python -m pip install -r shadow-lab/flux_gps/segmentation-requirements.txt
.venv-gps/bin/python -m pip install -r shadow-lab/flux_gps/api-requirements.txt
.venv-gps/bin/python -m pip check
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
# Vast checks both configured models on CUDA immediately after setup.
if [[ ${VAST_CUDA_PREFLIGHT:-0} != 1 ]]; then
echo "Checking CPU segmentation"
INFERENCE_DEVICE=cpu .venv-gps/bin/python - <<'PY'
import os
from vehicle_pipeline.segmentation import Segmenter
models = (os.environ.get('ORIGINAL_MODEL') or 'birefnet-general',
          os.environ.get('GENERATED_MODEL') or 'u2net')
for name in dict.fromkeys(models):
    print('Segmentation ready:', name, Segmenter(model=name,threads=2).providers, flush=True)
PY
fi
echo "Recording installed packages"
.venv-gps/bin/python -m pip freeze > .cache/gps-environment.txt
.venv-flux/bin/python -m pip freeze > .cache/flux-environment.txt
printf '\nFlux and segmentation dependencies installed.\n'
