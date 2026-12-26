#!/usr/bin/env bash
cd "$(dirname "$0")/../../.."
WAVE=410 SEED=67000 bash analysis/generalization/prompt_screen.sh r7 >> runs/prompt_screen/r7.log 2>&1
sleep 20
WAVE=410 SEED=68000 bash analysis/generalization/prompt_screen.sh r8 >> runs/prompt_screen/r8.log 2>&1
