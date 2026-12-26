#!/usr/bin/env bash
# Waits for the training run, makes the scaled copies, runs round r3, then scores the adapters on held-out base replies.
cd "$(dirname "$0")/../../.."
until grep -qE "all completed|FAILED" runs/distill/v1_a2.status; do sleep 15; done
grep -q "all completed" runs/distill/v1_a2.status || { echo "$(date -Is) stopped: training did not finish" >> runs/prompt_screen/r3/status; exit 1; }
source .venv/bin/activate
[ -e checkpoints/distill/v1_a2/step50x2.25 ] || PYTHONPATH="$PWD" python analysis/generalization/distill.py scale --adapter checkpoints/distill/v1_a2/step50 --by 1.5,2.25
WAVE=132 SEED=63000 bash analysis/generalization/prompt_screen.sh r3
