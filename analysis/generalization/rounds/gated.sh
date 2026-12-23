#!/usr/bin/env bash
# Stage 1c: from v1_a2/step50, on its own replies of round r5; wrong replies are pulled back to the base model.
cd "$(dirname "$0")/../.."
A=analysis/generalization/after.sh
common="--start checkpoints/distill/v1_a2/step50 --replies runs/prompt_screen/r5 --arm v1_direct --steps 50 --batch 8 --lr 1e-4 --answer-weight 0.5"
bash $A - gate_code2 python analysis/generalization/distill.py train $common --a 1 --a-by code=2 --out checkpoints/distill/gate_code2
bash $A - gate_a2 python analysis/generalization/distill.py train $common --a 2 --out checkpoints/distill/gate_a2
