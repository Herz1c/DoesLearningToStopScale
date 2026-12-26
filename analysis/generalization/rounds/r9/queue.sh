#!/usr/bin/env bash
# waits for both trainings of runs/distill/stop.sh, then asks both models the guard questions
cd "$(dirname "$0")/../../.."
until grep -qE "all completed|FAILED" runs/distill/gate2_stop.status 2>/dev/null; do sleep 20; done
WAVE=410 SEED=69000 bash analysis/generalization/prompt_screen.sh r9 >> runs/prompt_screen/r9.log 2>&1
