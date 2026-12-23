#!/usr/bin/env bash
# Round r10 (runs/prompt_screen/r10/PLAN.md): the gated training with the repaired target, then the guard questions.
cd "$(dirname "$0")/../.."
A=analysis/generalization/after.sh
common="--arm v1_direct --steps 50 --batch 8 --lr 1e-4 --answer-weight 0.5 --a 1 --a-by math=2,code=2,choice=2 --close prompt --cap 2 --stop-weight 0.2"
bash $A - gate_close python analysis/generalization/distill.py train $common --start checkpoints/distill/v1_a2/step50 --replies runs/prompt_screen/r5 --out checkpoints/distill/gate_close
bash $A - gate2_close python analysis/generalization/distill.py train $common --start checkpoints/distill/gate_code2/step50 --replies runs/prompt_screen/r8,runs/prompt_screen/r5 --out checkpoints/distill/gate2_close
WAVE=410 SEED=70000 bash analysis/generalization/prompt_screen.sh r10 >> runs/prompt_screen/r10.log 2>&1
