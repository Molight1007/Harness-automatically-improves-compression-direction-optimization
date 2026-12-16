#!/bin/bash
# Upload the compression agent to the HGM server and prepare a working copy.
# Usage: SQUEEZE_HOST=root@host SQUEEZE_SSH_KEY=~/.ssh/key bash squeeze/deploy.sh [remote_dir]
set -euo pipefail

HOST="${SQUEEZE_HOST:?set SQUEEZE_HOST, e.g. root@example.com}"
KEY="${SQUEEZE_SSH_KEY:-$HOME/.ssh/id_rsa}"
REMOTE="${1:-/opt/hgm/squeeze}"
WORK="/opt/hgm/squeeze_runs/$(date +%Y%m%d)"

ssh -i "$KEY" -o BatchMode=yes -o ConnectTimeout=15 "$HOST" "rm -rf $REMOTE && mkdir -p $REMOTE"
scp -i "$KEY" -o BatchMode=yes -q squeeze/*.py "$HOST:$REMOTE/"
ssh -i "$KEY" -o BatchMode=yes "$HOST" "cd $REMOTE && /opt/hgm/venv/bin/python -m py_compile *.py && echo UPLOAD_OK && ls"

ssh -i "$KEY" -o BatchMode=yes "$HOST" "mkdir -p $WORK && rm -rf $WORK/agent && cp -r /opt/hgm/repo/best_agent $WORK/agent && echo WORK_COPY_OK && find $WORK/agent -name '*.py' | wc -l"
echo "remote=$REMOTE work=$WORK"
