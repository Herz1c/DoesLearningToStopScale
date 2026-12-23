#!/usr/bin/env bash
# after.sh <status file to wait for, or -> <name> <command...>: runs one distill.py command when the card is free.
# Log and status: runs/distill/<name>.log, runs/distill/<name>.status
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source .venv/bin/activate
wait_for=$1 name=$2; shift 2
mkdir -p runs/distill
status=runs/distill/$name.status
say() { echo "$(date -Is) $*" | tee -a "$status"; }
export PYTHONUNBUFFERED=1 PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 PYTORCH_ALLOC_CONF=expandable_segments:True
BASE_MODEL=$(python -c 'from huggingface_hub import snapshot_download as d
from evaluation.protocol import REVISIONS as R
print(d("Qwen/Qwen3-4B", revision=R["Qwen/Qwen3-4B"], local_files_only=True))') || exit 1
export BASE_MODEL
if [ "$wait_for" != - ]; then
    until grep -qE "all completed|stopped|FAILED" "$wait_for"; do sleep 20; done
fi
until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 2000 ]; do sleep 10; done
say "$name started"
if "$@" >> "runs/distill/$name.log" 2>&1; then say "$name: all completed"; else say "$name FAILED"; fi
