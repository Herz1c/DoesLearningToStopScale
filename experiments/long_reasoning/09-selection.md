# 09 · Score each arm and lock a finalist

[Run order](README.md) → **Selection** → [10](10-replication.md)

Use this page after each arm. Generate the shared dev base once on the RTX after E0. Use **dev** until the winner and restricted-training recipe are frozen. Generation and the original accuracy comparison work now for ordinary adapters. Controllers require the E1 wrapper. Checkpoint sweeps add hours, so log actual costs.

## Where each part runs

- **RTX** — run A once, then B–C for E2A through E2D. After base judging, send the complete `$R/dev/base` folder and its SHA-256 manifest to the same relative path on Perun. Verify before running C. Skip A on Perun.
- **Perun F1** — score the frozen controller with its own wrapper and C. Include probe costs. Keep this inside the controller budget.
- **Perun F4** — use one H200 for 4–6 h total for the eight RL checkpoints, four each from 07 and 08. Run B–C for each and save each result immediately. Historical 160-question jobs took about 25–27 minutes of generation per checkpoint. This dev set has 200 questions. After two checkpoints, project remaining time. If it exceeds the budget, transfer the remaining checkpoints to the RTX and finish there before ranking. Do not silently drop slow arms. An all-RTX sweep was budgeted at 10–16 h including grading.
- **Handoff** — copy completed Perun arm directories, JSON summaries, cost reports, logs, manifests and candidate artifacts back to the RTX. Keep the original base and unrelated arms intact. Verify hashes and full counts. Use D once on the RTX after all planned arms finish. If close results could depend on hardware, recheck leading candidates together on the RTX on dev before freezing the winner. Record both sets of results.
- **Confirmation** — both full and restricted candidates and a fresh matched base run on the RTX after 10 locks both recipes.

## A. One base per split

```bash
export SPLIT=dev
sha256sum -c "$R/inputs.sha256"
python stopping/long_rollouts.py --data "$R/inputs/$SPLIT.jsonl" --out "$R/$SPLIT/base" \
  --samples 4 --max-tokens 32768 --seed 44000 --wave 40 --judge-later
python stopping/readouts.py "$R/$SPLIT/base" --regrade
```

Use `export PROBES=0` for standard adapters before section C.

After judging the shared dev base on the RTX, record its hash. Run only the verification line again on Perun after copying the directory. Use repository-relative paths on both hosts.

```bash
sha256sum "$R/dev/base/rollouts.jsonl" > "$R/dev/base/rollouts.sha256"
sha256sum -c "$R/dev/base/rollouts.sha256"
```

## B. One adapter at a time

On a new shell restore the 00 variables and set `export SPLIT=dev` for development or `export SPLIT=confirm` only after the lock in 10. Set both variables for the current arm. The example uses E2A. For RL use a distinct name per checkpoint, e.g. `ARM=e3a_step20` with `ADAPTER="$C/e3a/step20"`. Do not reuse the output of a different arm. For E1 place equivalent rollout records under its own arm folder and include `extra_tokens` per draw for every paid token outside the retained output.

```bash
export ARM=e2a ADAPTER="$C/e2a"
test -s "$ADAPTER/adapter_config.json"
python stopping/long_rollouts.py --data "$R/inputs/$SPLIT.jsonl" --out "$R/$SPLIT/$ARM" \
  --adapter "$ADAPTER" --samples 4 --max-tokens 32768 --seed 44000 --wave 40 --judge-later
python stopping/readouts.py "$R/$SPLIT/$ARM" --regrade
```

## C. Check coverage and compute paid cost before comparing

The original validator compares only overlapping question IDs and excludes probe cost. The following check assumes standard single-answer records for ordinary LoRAs. Set `export PROBES=1` for a branching policy and `export PROBES=0` for ordinary adapters. Count a reused probe answer once.

```bash
: "${ARM:?set ARM}" "${SPLIT:?set SPLIT}" "${PROBES:?set PROBES to 0 or 1}"
python - <<'PY'
import os,json,pathlib
root=pathlib.Path(os.environ['R'])
split,arm=os.environ['SPLIT'],os.environ['ARM']
p=root/split
qs=list(map(json.loads,(root/'inputs'/(split+'.jsonl')).open()))
assert len(qs)=={'dev':200,'confirm':300}[split]
assert os.environ['PROBES'] in ('0','1') and arm!='base'
def check(name):
    seen=set()
    paid=0
    for row in map(json.loads,(p/name/'rollouts.jsonl').open()):
        i,j=row['question_id'],row['sample']
        assert 0<=i<len(qs) and j in range(4) and (i,j) not in seen
        assert row['prompt']==qs[i]['prompt'] and row['domain']==qs[i]['domain']
        assert type(row['correct']) is bool and type(row['finished']) is bool
        if name!='base' and os.environ['PROBES']=='1': assert 'extra_tokens' in row
        extra=row.get('extra_tokens',0)
        assert extra>=0 and row['tokens']>=row['thinking_tokens']>=0
        paid+=row['tokens']+extra
        seen.add((i,j))
    assert len(seen)==4*len(qs)
    return paid
base,other=check('base'),check(arm)
result=dict(base=base,candidate=other,saved=1-other/base)
print(result)
(p/(arm+'.cost.json')).write_text(json.dumps(result,indent=2))
PY
python stopping/long_validate.py "$R/$SPLIT/base" "$ARM=$R/$SPLIT/$ARM" \
  --draws 10000 --out "$R/$SPLIT/$ARM.json" | tee "$R/logs/${SPLIT}_${ARM}.txt"
```

## D. Choose once

- [ ] Check the judge logs for failed jobs and timeouts. Review the [shared screen](README.md). The validator's verdict covers overall and bucket accuracy only. Manually check the extra domain, sample-size and paid-cost requirements. Add the paired transition counts, p95 latency and format diagnostics to each result card.
- [ ] Rank only qualifying candidates by pooled total savings. Break exact ties by higher worst-bucket accuracy change, then fewer probe calls, then alphabetical ID. Report a static-budget comparator at similar accuracy. Save all failures.
- [ ] If none passes, stop promotion. Revisit E0 failures, cost accounting or the optional RL pair before creating a new dated protocol. Keep confirmation closed.
- [ ] Otherwise write `$R/winner.json` with the arm, base revision, checkpoint hash, reader, threshold, training recipe, data hashes, dev results and held-out selection rule. Repeat the finalist from scratch with seeds 1 and 2 as a robustness check if budget allows. Report both, never replace the original seed with the best repeat.

Proceed to [10](10-replication.md) only after locking the recipe.
