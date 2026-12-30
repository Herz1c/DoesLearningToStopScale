#!/usr/bin/env bash
# The change of 29 December in rounds/local1/PLAN.md. Waits for local_gate.sh; only if that ended with "fewer than ... located
# replies" it makes and locates two more replies per question, then starts local_gate.sh again, which goes on from there.
#     tmux new-session -d -s local1x 'bash analysis/generalization/local_gate_extra.sh'
set -Eeuo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source .venv/bin/activate
M=runs/prompt_screen/local1 F=runs/prompt_screen/local1_extra G=analysis/generalization/local_gate.py
mkdir -p "$F"
export PYTHONUNBUFFERED=1 PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 VLLM_USE_FLASHINFER_SAMPLER=0 JUDGE_WORKERS=2
BASE_MODEL=$(python -c 'from huggingface_hub import snapshot_download as d
from evaluation.protocol import REVISIONS as R
print(d("Qwen/Qwen3-4B", revision=R["Qwen/Qwen3-4B"], local_files_only=True))')
export BASE_MODEL
say() { echo "$(date -Is) extra: $*" | tee -a "$M/chain.status"; }
trap 'say "FAILED in $now"' ERR
now=waiting
until [ -e "$M/measure.done" ] || grep -q "FAILED" "$M/chain.status"; do sleep 20; done
if [ -e "$M/measure.done" ]; then say "not needed"; exit 0; fi
if ! grep -q "FAILED in measure" "$M/chain.status" || ! grep -q "STOP: fewer than" "$M/measure.log"; then
    say "not started, the run failed for another reason"; exit 1
fi
gpu_free() { until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 2000 ]; do sleep 10; done; }
once() { now=$1; shift; [ -e "$F/$now.done" ] && return 0; gpu_free; say "$now started"; "$@" >> "$F/$now.log" 2>&1; touch "$F/$now.done"; say "$now done"; }
once prepare python $G prepare --folder $F
WAVE=400 SEED=98000 once replies bash analysis/generalization/prompt_screen.sh local1_extra
for k in 1 2 3; do
    once cut$k python $G cut --folder $F --round $k
    once grade$k python $G cut --folder $F --round $k --grade
done
now=restart
say "the main run goes on"
exec bash analysis/generalization/local_gate.sh
