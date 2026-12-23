#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ ! -x .venv-gps/bin/python || ! -x .venv-flux/bin/python ]]; then
  echo "Run bash shadow-lab/flux_gps/setup.sh first." >&2
  exit 1
fi
mkdir -p .cache
exec 9>.cache/vehicle-service.lock
runner=(.venv-gps/bin/python -u shadow-lab/flux_gps/run.py)
if flock -n 9; then
  echo "Standalone GPU batch (no API or resident service)"
  exec "${runner[@]}" --original-seg-model "${ORIGINAL_MODEL:-birefnet-general}" \
    --generated-seg-model "${GENERATED_MODEL:-u2net}" "$@"
elif [[ -S .cache/resident/service.sock && -s .cache/resident/auth.key ]]; then
  echo "Using resident models"
  exec "${runner[@]}" --persistent "$@"
else
  echo "Startup or another batch holds the lock. Inspect active processes and the latest startup messages." >&2
  ps -eo pid,etime,stat,args | grep -E '[s]etup.sh|[u]nittest|[r]esident.py|[s]upervise.py|[v]ast/start.sh|[f]lux_gps/run.py' >&2 || true
  tail -n 8 /workspace/vehicle-startup.log >&2 || true
  exit 1
fi
