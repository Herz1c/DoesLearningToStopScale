# 07 · E3A · Establish the no-length-bonus RL control

[02](02-controller.md) → **E3A** → [08](08-efficiency-rl.md) · **Perun F2, one H200, 8–10 h**

**Question** — how much improvement comes from another round of on-policy training alone? Start from base. The existing LASER trainer with bonus zero keeps its correctness and malformed-output penalties. Use those exact penalties in 08 as well.

## Smoke, then train

Run after F1 releases the H200 or if E1 is blocked. Do not wait for E2D under the full schedule. Restore [00](00-setup.md) variables. The online engine grades during training, including isolated retries. Repeat the judge check on this host. Test memory at the actual context length. Use the previous [H200 settings](../../PREREGISTRATION.md) of 0.70 engine memory share and 256 maximum sequences. Charge smoke testing to F6.

```bash
python stopping/train_laser.py --split "$R/split" --out "$C/e3a_smoke" \
  --steps 1 --prompts 2 --group 8 --bonus 0 --max-tokens 32768 \
  --vllm-memory 0.70 --max-seqs 256 --seed 0
```

Check adapter loading, valid outputs, peak memory, judge results and the optimizer update on a mixed group. If the trainer runs out of memory, reduce engine share and rerun both arms with identical settings. Never continue the full job from the smoke adapter.

```bash
python stopping/train_laser.py --split "$R/split" --out "$C/e3a" \
  --steps 50 --prompts 16 --group 8 --bonus 0 --every 10 --lr 0.00001 \
  --max-tokens 32768 --vllm-memory 0.70 --max-seqs 256 --seed 0 \
  | tee "$R/logs/e3a.log"
test -s "$C/e3a/step50/adapter_config.json"
```

**Check** — 50 steps, 800 groups, 6,400 generated answers. Record active sequences, total generated tokens, accuracy by domain, unreadable rate, cap rate and step times from `$C/e3a/log.jsonl`. Record charged GPU-hours separately from Slurm accounting. A group with identical reward has zero centered advantage. Inspect any run where every group is inactive.

Keep steps 20, 30, 40 and 50 for [09](09-selection.md). Charge their evaluation to F4 after F3. Use arm names such as `e3a_step20`. Keep 50 as the fixed paired endpoint and separately report the best qualifying checkpoint for deployment. Proceed to [08](08-efficiency-rl.md). RTX fallback takes about 20–28 h. Use `--vllm-memory 0.55 --max-seqs 128` on the RTX for both RL arms, and record any hardware deviation.
