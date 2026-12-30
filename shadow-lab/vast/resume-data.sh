#!/usr/bin/env bash
# Reuse this checkout and its downloads after a runtime upgrade on Vast.
set -euo pipefail
cd "$(dirname "$0")/../.."
umask 077
[[ "$(uname -s)" == Linux ]] || { echo 'Run on the Vast instance.' >&2; exit 1; }
[[ ${1:-} == --restart-idle-service && $# == 1 ]] || {
  echo 'When the API is idle, run bash shadow-lab/vast/resume-data.sh --restart-idle-service' >&2
  exit 2
}
mkdir -p .cache
pidfile=.cache/vehicle-supervisor.pid
if [[ -s "$pidfile" ]]; then
  pid=$(cat "$pidfile")
  [[ "$pid" =~ ^[1-9][0-9]+$ ]] || { echo 'Invalid supervisor PID.' >&2; exit 1; }
  if [[ -d "/proc/$pid" ]]; then
    # A stale PID must never stop an unrelated process.
    if [[ "$(readlink -f "/proc/$pid/cwd")" != "$PWD" ]] ||
       ! grep -zFxq 'shadow-lab/vast/supervise.py' "/proc/$pid/cmdline"; then
      echo 'Supervisor identity mismatch. No process stopped.' >&2
      exit 1
    fi
    echo "Stopping this checkout's old supervisor (PID $pid)"
    kill -TERM "$pid"
  fi
fi
flock -w 90 .cache/vehicle-service.lock true || {
  echo 'Vehicle service or another GPU job is still running. No update attempted.' >&2
  exit 1
}
mkdir -p .cache/resident
flock -w 30 .cache/resident/service.lock true || {
  echo 'Standalone resident still running. Stop it before retrying.' >&2
  exit 1
}

# start.sh refreshes both environments when its setup fingerprint changes.
# Only observe the new log, never an old readiness message.
log=$(mktemp .cache/data-startup.XXXXXX)
echo "Starting the service. Setup log: $PWD/$log"
nohup bash shadow-lab/vast/start.sh >"$log" 2>&1 </dev/null &
launcher=$!
deadline=$((SECONDS+2400))
while ! grep -Fxq 'VEHICLE API READY' "$log"; do
  if ! kill -0 "$launcher" 2>/dev/null || (( SECONDS >= deadline )); then
    tail -n 40 "$log" >&2
    echo "Startup did not finish. Inspect $log before retrying." >&2
    exit 1
  fi
  tail -n 1 "$log"
  sleep 5
done
grep -E 'CUDA embedding|inference passed|VEHICLE API READY' "$log"

# Exercise both real edits and both masks before queuing the rest. Completed
# work is reused by the full run, including this first example.
runner=(.venv-gps/bin/python -u shadow-lab/flux_gps/prepare_data.py)
"${runner[@]}" --limit 1
exec "${runner[@]}"
