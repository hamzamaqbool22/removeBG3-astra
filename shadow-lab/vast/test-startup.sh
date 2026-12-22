#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
.venv-gps/bin/python -u shadow-lab/flux_gps/run.py --persistent "$@"
