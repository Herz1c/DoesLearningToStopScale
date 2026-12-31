#!/usr/bin/env bash
# All of round short1 (rounds/short1/PLAN.md) on the RTX box, about 14 hours. From the repo root, in tmux:
#     tmux new-session -d -s short1 'bash analysis/generalization/shortest_sft.sh'
# Start it again with the same command after a stop: finished steps are kept. Only an interrupted training starts over;
# move its unfinished folder checkpoints/distill/short1 away first.
set -Eeuo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source .venv/bin/activate
F=runs/prompt_screen/short1 G=analysis/generalization/shortest_sft.py SCREEN=analysis/generalization/prompt_screen.sh
mkdir -p "$F"
exec 8> "$F/.chain"; flock -n 8 || { echo "already running"; exit 1; }
export PYTHONUNBUFFERED=1 PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 VLLM_USE_FLASHINFER_SAMPLER=0 JUDGE_WORKERS=2
export PYTORCH_ALLOC_CONF=expandable_segments:True
BASE_MODEL=$(python -c 'from huggingface_hub import snapshot_download as d
from evaluation.protocol import REVISIONS as R
print(d("Qwen/Qwen3-4B", revision=R["Qwen/Qwen3-4B"], local_files_only=True))')
export BASE_MODEL
say() { echo "$(date -Is) $*" | tee -a "$F/chain.status"; }
trap 'if grep -qs "^STOP" "$F/$now.log"; then say "STOPPED by a rule in $now"; else say "FAILED in $now"; fi' ERR
gpu_free() { until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 2000 ]; do sleep 10; done; }
once() { now=$1; shift; [ -e "$F/$now.done" ] && return 0; gpu_free; say "$now started"; "$@" >> "$F/$now.log" 2>&1; touch "$F/$now.done"; say "$now done"; }

once prepare python $G prepare
WAVE=1250 SEED=99000 once replies bash $SCREEN short1
once choose python $G choose
once train python $G train
once check_prepare python $G check-prepare
WAVE=480 SEED=104000 once check_replies bash $SCREEN short1_check
once check python $G check
once test_prepare python $G test-prepare
WAVE=390 SEED=106000 once test_replies bash $SCREEN short1_test
once test python $G test
say "all completed"
