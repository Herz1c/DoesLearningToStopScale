#!/usr/bin/env bash
# Waits for the held-out scoring, makes the weaker copy of the adapter, runs round r4.
cd "$(dirname "$0")/../../.."
until grep -qE "all completed|FAILED" runs/distill/score_v1_a2.status; do sleep 10; done
source .venv/bin/activate
[ -e checkpoints/distill/v1_a2/step50x0.625 ] || PYTHONPATH="$PWD" python analysis/generalization/distill.py scale --adapter checkpoints/distill/v1_a2/step50 --by 0.625
WAVE=165 SEED=64000 bash analysis/generalization/prompt_screen.sh r4
