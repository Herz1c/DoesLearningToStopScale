# 03 · E2A · Reproduce trace supervision on the common training split

[01](01-reader.md) → **E2A** → [04](04-close-weight.md) · RTX 3–4 h

Start on the RTX while [02](02-controller.md) runs on Perun. No controller outputs are needed. Reuse the local development base from 09 A.

**Purpose** — establish a fresh comparison for the next three arms. Use only 802 training question IDs. The historical adapter used all 962. Its scores cannot substitute for this control.

## Filter the archived rows once

```bash
mkdir -p "$R/e2"
python - <<'PY'
import os,json,pathlib
p=pathlib.Path(os.environ['R'])
train=set(json.loads((p/'split/split.json').read_text())['training'])
assert len(train)==802
src=p/'archive/runs/4b_long/pilot/trace.jsonl'
keys=set()
with (p/'e2/original.jsonl').open('x') as out:
    for line in src.open():
        row=json.loads(line)
        if int(row['key'].split(':')[1]) in train:
            assert row['key'] not in keys
            keys.add(row['key'])
            out.write(line)
assert keys
print('retained trace rows',len(keys))
PY
sha256sum "$R/e2/original.jsonl"
```

For the supplied archive expect **1,020 trace rows** after filtering. Investigate any discrepancy before training.

## Train with the existing code

```bash
python stopping/train_long.py --data "$R/e2/original.jsonl" --out "$C/e2a" \
  --epochs 2 --lr 0.0001 --rank 16 --alpha 32 --batch 16 \
  --max-length 40000 --seed 0 --save-every 20 | tee "$R/logs/e2a.log"
test -s "$C/e2a/training_args.json"
```

Record row count, dropped rows, optimizer steps, tokens, learning rate, checkpoint hash and realized close coefficient shares. Confirm a fresh start from base. The trainer restarts optimizer moments on resume. Log any interruptions and rerun cleanly for a matched final comparison. Use the final checkpoint for all four E2 arms.

**Evaluate** — follow [09](09-selection.md) with `ARM=e2a` and the matching adapter. Report math, code, cap hits, answer migration and first-close lengths. This control is valid if split, code and training settings match, even if it fails accuracy. Proceed to [04](04-close-weight.md).
