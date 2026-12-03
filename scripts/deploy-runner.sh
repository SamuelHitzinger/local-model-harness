#!/usr/bin/env bash
# Sync the repo to the GPU box over SSH and restart the runner.
#   scripts/deploy-runner.sh [user@host] [remote_dir]
set -euo pipefail
HOST="${1:-${LMH_RUNNER_SSH:-samue@samuel-pc}}"
DEST="${2:-${LMH_RUNNER_DIR:-C:/Users/samue/Projects/local-model-harness}}"
cd "$(dirname "$0")/.."
tar --exclude=.git --exclude=.venv --exclude='__pycache__' --exclude=.pytest_cache \
    --exclude=.ruff_cache --exclude=lmh.toml --exclude=runner.toml -czf - . \
  | ssh "$HOST" "powershell -NoProfile -Command \"New-Item -ItemType Directory -Force -Path '$DEST' | Out-Null; tar -xzf - -C '$DEST'\""
ssh "$HOST" "powershell -NoProfile -ExecutionPolicy Bypass -File \"$DEST/runner/scripts/restart-runner.ps1\""
echo "deployed to $HOST:$DEST"
