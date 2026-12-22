# Paste this entire block into Vast On-start (SSH/Jupyter mode).
mkdir -p /workspace
nohup bash -c '
set -eu
umask 077
export GIT_TERMINAL_PROMPT=0
cd /workspace
if ! command -v git >/dev/null || ! command -v flock >/dev/null; then
  apt-get update
  apt-get install -y git util-linux ca-certificates
fi
exec 8>/workspace/vehicle-bootstrap.lock
flock -n 8 || exit 0
branch=codex/vast-service
repo=https://github.com/hamzamaqbool22/removeBG3-astra.git
dir=/workspace/removeBG3-astra
if [ ! -d "$dir/.git" ]; then
  git clone --branch "$branch" --single-branch "$repo" "$dir"
fi
cd "$dir"
test "$(git remote get-url origin)" = "$repo" || { echo "Unexpected origin"; exit 1; }
test "$(git branch --show-current)" = "$branch" || { echo "Unexpected branch"; exit 1; }
if git fetch origin "$branch"; then
  git merge --ff-only FETCH_HEAD
else
  echo "Fetch failed. Using installed checkout."
fi
git log -1 --oneline
exec bash shadow-lab/vast/start.sh
' >>/workspace/vehicle-startup.log 2>&1 </dev/null &
