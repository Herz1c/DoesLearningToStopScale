#!/usr/bin/env bash
cd "$(dirname "$0")/../../.."
until grep -qsE "all completed|FAILED" runs/distill/gate_a2.status; do sleep 15; done
[ -d checkpoints/distill/gate_code2/step50 ] && [ -d checkpoints/distill/gate_a2/step50 ] || { echo "$(date -Is) FAILED: a gated model is missing" >> runs/prompt_screen/r6/status; exit 1; }
sleep 20
WAVE=410 SEED=66000 bash analysis/generalization/prompt_screen.sh r6 >> runs/prompt_screen/r6.log 2>&1
