#!/usr/bin/env bash
# One isolated H200 allocation for the RL extension.
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --output=runs/stop_v3/logs/slurm-%j.out
set -Eeuo pipefail
umask 077
export R=runs/stop_v3 C=checkpoints/stop_v3 E=runs/stop_v3/e3
export DEVICE=$1
export RESTART=$2
if [[ $DEVICE == H200 ]]; then
    export RL_END=${SLURM_JOB_END_TIME:-$(($(date +%s)+16200))}
    source experiments/long_reasoning/rl_env.sh
    sha256sum --quiet -c "$E"/{train,F6B}.sha256
    extra=(--vllm-memory 0.70 --max-seqs 256)
else
    test "$DEVICE" = RTX
    exec 9>"$R/rtx.lock"
    flock -w 600 9
    source .venv/bin/activate
    export JUDGE_WORKERS=2 PYTHONUNBUFFERED=1 PYTHONPATH=$PWD HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0
    BASE_MODEL=$(cat "$R/model.txt")
    export BASE_MODEL
    python -c 'from stopping.code_tasks import self_test; err=self_test(); assert not err,err'
    python stopping/long_tasks.py --judge-timing | tee "$E/retry.judge"
    tail -1 "$E/retry.judge" | grep -q '24/24 passed'
    extra=(--vllm-memory 0.55 --max-seqs 128)
    nvidia-smi --query-gpu=timestamp,name,memory.used,utilization.gpu --format=csv -l 15 9>&- > "$R/logs/rl-retry.gpu.csv" &
    monitor=$!
    trap 'kill "$monitor" 2>/dev/null || true' EXIT
fi
sha256sum --quiet -c "$E"/{retry,F2}.sha256 "$R"/{inputs,protocol,code}.sha256
python -m unittest experiments.long_reasoning.test_rl
python -m experiments.long_reasoning.rl_resume --split "$R/split" --out "$C/e3b_retry" \
    --steps 50 --prompts 16 --group 8 --bonus 0.05 --every 10 --lr 0.00001 \
    --max-tokens 32768 "${extra[@]}" --seed 0 | tee "$R/logs/e3b-retry-$DEVICE.log"
date -Is > "$E/retry-$DEVICE.ok"
