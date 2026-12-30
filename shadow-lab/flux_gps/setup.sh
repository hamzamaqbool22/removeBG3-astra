#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p .cache
PYTHON="${GPS_PYTHON:-python3}"
"$PYTHON" -c 'import sys; assert (3,11) <= sys.version_info[:2] <= (3,12), "Use Python 3.11 or 3.12"'
# Use the same Blackwell-capable runtime for the encoder and ONNX's CUDA libraries.
install_cuda_runtime() {
  "$1" -m pip install 'torch==2.9.1+cu128' 'torchvision==0.24.1+cu128' \
    --index-url https://download.pytorch.org/whl/cu128
  "$1" -u - <<'PY'
import sys
import torch

if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise SystemExit('A CUDA GPU with bfloat16 support is required')
print(sys.executable, torch.__version__, 'CUDA', torch.version.cuda,
      torch.cuda.get_device_name(), 'capability', torch.cuda.get_device_capability())
# Device discovery can succeed on a GPU with no compatible kernels. Exercise
# the embedding lookup used by FLUX and a BF16 matrix multiplication.
weight = torch.ones((64, 64), device='cuda', dtype=torch.bfloat16)
tokens = torch.tensor([0, 1], device='cuda')
result = torch.nn.functional.embedding(tokens, weight) @ weight
torch.cuda.synchronize()
if result[0, 0].item() != 64:
    raise SystemExit('Unexpected CUDA test result')
print('CUDA embedding and matrix multiplication passed')
PY
}

# Keep the existing environment name so installed Vast instances can upgrade in place.
"$PYTHON" -m venv .venv-gps
.venv-gps/bin/python -m pip install --upgrade pip
install_cuda_runtime .venv-gps/bin/python
.venv-gps/bin/python -m pip uninstall -y onnxruntime
.venv-gps/bin/python -m pip install -r shadow-lab/flux_gps/segmentation-requirements.txt
.venv-gps/bin/python -m pip install -r shadow-lab/flux_gps/api-requirements.txt
.venv-gps/bin/python -m pip check
"$PYTHON" -m venv .venv-flux
.venv-flux/bin/python -m pip install --upgrade pip
install_cuda_runtime .venv-flux/bin/python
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
