#!/usr/bin/env bash
# One isolated H200 allocation for the RL extension.
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --output=runs/stop_v3/logs/slurm-%j.out
set -Eeuo pipefail
source experiments/long_reasoning/rl_env.sh
sha256sum --quiet -c "$E/train.sha256"
case "$1" in
  F2) arm=e3a; bonus=0; smoke=F6A ;;
  F3) arm=e3b; bonus=0.05; smoke=F6B; test -s "$E/F2.ok"; sha256sum --quiet -c "$E/F2.sha256" ;;
  *) exit 2 ;;
esac
test -s "$E/$smoke.ok"
sha256sum --quiet -c "$E/$smoke.sha256"
test ! -e "$C/$arm"
test ! -e "$R/logs/$arm.log"
python -m unittest experiments.long_reasoning.test_rl
python -m experiments.long_reasoning.rl_train --split "$R/split" --out "$C/$arm" \
    --steps 50 --prompts 16 --group 8 --bonus "$bonus" --every 10 --lr 0.00001 \
    --max-tokens 32768 --vllm-memory 0.70 --max-seqs 256 --seed 0 | tee "$R/logs/$arm.log"
python -m experiments.long_reasoning.rl_audit "$arm"
sha256sum "$C/$arm"/{training_args.json,log.jsonl,step{20,30,40,50}/{adapter_config.json,adapter_model.safetensors}} \
    "$E/$arm.training.csv" > "$E/$1.sha256"
sha256sum --quiet -c "$E/$1.sha256"
date -Is > "$E/$1.ok"
