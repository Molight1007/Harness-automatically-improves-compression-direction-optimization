#!/bin/bash
# Deploy squeeze from the GitHub main branch to the HGM server (versioned, no ad-hoc scp).
# Usage: SQUEEZE_HOST=root@host SQUEEZE_SSH_KEY=~/.ssh/key bash squeeze/deploy.sh [remote_repo] [remote_pkg]
# The server keeps a git clone (default /opt/hgm/harness) and a synced package copy
# (default /opt/hgm/squeeze). The script verifies both trees are equal after syncing.
set -euo pipefail

HOST="${SQUEEZE_HOST:?set SQUEEZE_HOST, e.g. root@example.com}"
KEY="${SQUEEZE_SSH_KEY:-$HOME/.ssh/id_rsa}"
REPO_DIR="${1:-/opt/hgm/harness}"
PKG_DIR="${2:-/opt/hgm/squeeze}"
REPO_URL="${SQUEEZE_REPO_URL:-https://github.com/Molight1007/Harness-automatically-improves-compression-direction-optimization.git}"
BRANCH="${SQUEEZE_BRANCH:-main}"

ssh -i "$KEY" -o BatchMode=yes -o ConnectTimeout=15 "$HOST" bash -s -- "$REPO_DIR" "$PKG_DIR" "$REPO_URL" "$BRANCH" <<'EOF'
set -euo pipefail
REPO_DIR="$1"; PKG_DIR="$2"; REPO_URL="$3"; BRANCH="$4"

if [ ! -d "$REPO_DIR/.git" ]; then
  git clone -q --branch "$BRANCH" "$REPO_URL" "$REPO_DIR"
fi
git -C "$REPO_DIR" fetch -q origin "$BRANCH"
git -C "$REPO_DIR" checkout -q "$BRANCH"
git -C "$REPO_DIR" reset --hard -q "origin/$BRANCH"
mkdir -p "$PKG_DIR"
rsync -a --delete --exclude '__pycache__' --exclude '*.pyc' "$REPO_DIR/squeeze/" "$PKG_DIR/"
COMMIT=$(git -C "$REPO_DIR" rev-parse HEAD)
printf '%s\n' "$COMMIT" > "$(dirname "$PKG_DIR")/squeeze_commit.txt"
git -C "$REPO_DIR" log -1 --oneline
diff -rq --exclude=__pycache__ --exclude='*.pyc' "$REPO_DIR/squeeze" "$PKG_DIR"
echo "DEPLOYED_COMMIT=$COMMIT"
EOF
