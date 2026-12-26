# 10 · Test generalization to reasoning lengths absent from training

[09](09-selection.md) → **Replication** → [11](11-agent.md) or [12](12-perun.md) · RTX for confirmation · **Perun F5 only for an RL retrain**

**Question** — does the selected method still work above 8k when fitted on questions with shorter base thinking? This holds out question-level mean length. A short-mean question may still generate a long individual trajectory.

## Choose the machine from the locked winner

- **Supervised, controller or static** — use the RTX for the restricted fit and evaluation. Allow roughly 9–24 h for the original replication plan, depending on method. Skip F5.
- **RL** — reserve one H200 for 4–10 h under F5 for restricted training. Prepare the ID list locally. Send the winner manifest, keep list and verified split to Perun. Match the original H200 settings and check the actual training IDs. A 50-step run can still take close to the full 10 h because the smaller pool is reshuffled. Stop at a saved checkpoint if needed and account for any continuation under F6 or move remaining work to the RTX. Never reduce steps just to meet the queue limit.
- **All methods** — return the full and restricted artifacts to the RTX. Verify hashes and use that one host for both final evaluations and the confirmation base. Budget this local evaluation separately for an RL winner. Extra seeds add time.

## Prepare a restricted training manifest

```bash
test -s "$R/winner.json"
mkdir -p "$R/held"
python - <<'PY'
import os,json,pathlib
p=pathlib.Path(os.environ['R'])
s=json.loads((p/'split/split.json').read_text())
keep={i for i in s['training'] if s['base'][str(i)]['thinking']<8000}
assert 0<len(keep)<len(s['training'])
(p/'held/train_ids.json').write_text(json.dumps(sorted(keep)))
print('selected',len(keep),'of',len(s['training']))
for name in ['original','conservative']:
    src=p/'e2'/(name+'.jsonl')
    if not src.exists(): continue
    with (p/'held'/(name+'.jsonl')).open('x') as out:
        for line in src.open():
            if int(json.loads(line)['key'].split(':')[1]) in keep: out.write(line)
PY
```

The supplied archive retains **556 of 802 training questions** with this filter.

1. **E2 winner** — rerun the selected training recipe from the base on the restricted rows. Recompute any data-dependent loss weight on those rows. Keep original epochs and settings. Write a new checkpoint under `$C/held`.
2. **E3 winner** — use the selected trainer's `--max-base-thinking 8000` filter, checking that the manifest exactly matches. Keep 50 steps and reshuffle on exhaustion. Preserve the frozen checkpoint rule. Do not initialize from a full-length adapter.
3. **E1 winner** — derive a separate keep list from E1's own two base draws. Never reuse calibration IDs across files. Restrict probe fitting, normalization, learned reader choices and threshold calibration to eligible questions. Recompute reader choices on eligible E0 questions if data-dependent. Use the same architecture and grid as before. If no eligible threshold passes, report failure.
4. **Static winner** — repeat any budget fitting on eligible questions only. Report this as a static baseline. It cannot establish learned extrapolation.

Check restricted fit on development once. Do not retune on long dev examples. Freeze the full and restricted artifacts **before** running either on confirmation. Then run [09 A–C](09-selection.md) with `export SPLIT=confirm` replacing the dev assignment. Generate one shared base and exactly the two locked candidates under distinct arm names. Do not choose a different checkpoint after viewing the results.

**Pass** — both full and restricted runs independently satisfy the shared screen, including ≥20 long questions. Show separate raw ≥8k counts and scores before any bucket merging. If underpowered, report inconclusive and plan an independent expansion. Save `$R/held/verdict.md` including uncertainty and both hashes. A failure ends the 27B path for this recipe. [11](11-agent.md) can still run as a separate exploratory study.
