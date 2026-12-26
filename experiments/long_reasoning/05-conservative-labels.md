# 05 · E2C · Keep only reliable early exits

[04](04-close-weight.md) → **E2C** → [06](06-combined.md) · RTX 4–6 h plus shared label preparation · keep the large archive local

**Question** — does requiring four successful fresh draws protect accuracy? Hold original per-completion mean CE fixed.

## Build a label filter

1. Join the 03 keys to the archived calibration rollouts and `$R/archive/runs/4b_long/pilot/answers.jsonl` using directory index, question ID and sample. Check the stored cut matches the row. Preserve all original whole rows.
2. For early rows require four of four finished, strictly correct, single-close-compatible answers and positive net saving versus the original total. Grade every answer via [grading.py](../../stopping/grading.py), including the sandbox for code. Use the original shortest passing target when eligible. Do not approximate code correctness from formatting.
3. For an unreliable cut use the original **whole** natural completion only when strict, finished and structurally valid. Never imitate an incorrect full answer. If no valid alternative exists, flag the row. For a matched comparison, remove that key from all four arms and repeat affected controls under new IDs. Record all exclusions.
4. For a pure label comparison use the original reader and its four stored draws throughout. If E0 requires a new reader, run an additional separately labeled comparison with common fresh draws for both label rules. Avoid mixing a reader change into the primary contrast.
5. Write `$R/e2/conservative.jsonl` in original key order. Preserve the trace schema of [long_examples.py](../../stopping/long_examples.py). Set whole-row metadata and original completion IDs consistently. Verify the same keys survive the 40k trainer filter across arms. Report cut retention, fallback count, mean length and p90 per domain.

## Train after the label file exists

```bash
test -s "$R/e2/conservative.jsonl"
python stopping/train_long.py --data "$R/e2/conservative.jsonl" --out "$C/e2c" \
  --epochs 2 --lr 0.0001 --rank 16 --alpha 32 --batch 16 \
  --max-length 40000 --seed 0 --save-every 20 | tee "$R/logs/e2c.log"
test -s "$C/e2c/training_args.json"
```

**Evaluate** — [09](09-selection.md) with `ARM=e2c`. Compare E2C minus E2A. Equal steps may expose more tokens, so report both and consider a matched-token sensitivity run. Save the label manifest and continue to [06](06-combined.md).
