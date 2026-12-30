#!/usr/bin/env bash
# All of round local1 (rounds/local1/PLAN.md) on the RTX box, about 14 hours. From the repo root, in tmux:
#     tmux new-session -d -s local1 'bash analysis/generalization/local_gate.sh'
# Start it again with the same command after a stop: finished steps are kept.
set -Eeuo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source .venv/bin/activate
F=runs/prompt_screen/local1 G=analysis/generalization/local_gate.py SCREEN=analysis/generalization/prompt_screen.sh
mkdir -p "$F"
exec 8> "$F/.chain"; flock -n 8 || { echo "already running"; exit 1; }
export PYTHONUNBUFFERED=1 PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 VLLM_USE_FLASHINFER_SAMPLER=0 JUDGE_WORKERS=2
export PYTORCH_ALLOC_CONF=expandable_segments:True
BASE_MODEL=$(python -c 'from huggingface_hub import snapshot_download as d
from evaluation.protocol import REVISIONS as R
print(d("Qwen/Qwen3-4B", revision=R["Qwen/Qwen3-4B"], local_files_only=True))')
export BASE_MODEL
say() { echo "$(date -Is) $*" | tee -a "$F/chain.status"; }
trap 'say "FAILED in $now"' ERR
gpu_free() { until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 2000 ]; do sleep 10; done; }
once() { now=$1; shift; [ -e "$F/$now.done" ] && return 0; gpu_free; say "$now started"; "$@" >> "$F/$now.log" 2>&1; touch "$F/$now.done"; say "$now done"; }

once prepare python $G prepare
WAVE=400 SEED=95000 once replies bash $SCREEN local1
for k in 1 2 3; do
    once cut$k python $G cut --round $k
    once grade$k python $G cut --round $k --grade
done
once measure python $G measure
once train_local python $G train --mask local
once train_whole python $G train --mask whole
once check_prepare python $G check-prepare
WAVE=400 SEED=96000 once check_replies bash $SCREEN local1_check
once check python $G check
once test_prepare python $G test-prepare
WAVE=780 SEED=97000 once test_replies bash $SCREEN local1_test
once test python $G test
say "all completed"
