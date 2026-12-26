# 00 · Prepare one isolated campaign

[Run order](README.md) · Next [01 · Reader](01-reader.md)

**Goal** — preserve the historical work and prepare comparable inputs. The archive check below is CPU-only. This checkout contains the 4B results archive. The fresh pool and GPU environment must be present on the training host.

## 1. Start each shell at the repository root

Use Bash. Re-export these variables after reconnecting. Use a new campaign name if you change the protocol.

```bash
set -euo pipefail
export R=runs/stop_v3 C=checkpoints/stop_v3
export BASE_MODEL=Qwen/Qwen3-4B JUDGE_WORKERS=2
export PYTHONUNBUFFERED=1 VLLM_USE_FLASHINFER_SAMPLER=0
mkdir -p "$R"/{archive,inputs,logs,dev} "$C"
```

## 2. Recover the previous calibration on CPU once

Run this block once in a new campaign. It reads only named members of the local result archive and reconstructs input rows in their original order. Never extract into the historical run folders. Keep the reconstructed questions private.

```bash
test ! -e "$R/archive/runs"
tar -xzf results_4b_long.tar.gz -C "$R/archive" \
  runs/4b_long_cal/rollouts.jsonl runs/4b_long_cal/readouts.jsonl \
  runs/4b_long/pilot/trace.jsonl runs/4b_long/pilot/answers.jsonl \
  runs/4b_long/val/base/rollouts.jsonl
python - <<'PY'
import os,json,pathlib
root=pathlib.Path(os.environ['R'])
for name,source,count in [('cal','4b_long_cal',962),('old_val','4b_long/val/base',300)]:
    rows={}
    for line in (root/'archive/runs'/source/'rollouts.jsonl').open():
        x=json.loads(line)
        row={k:x[k] for k in 'prompt answer source task domain tests entry_point functions variant part name rating contest'.split() if k in x}
        assert rows.setdefault(x['question_id'],row)==row
    assert set(rows)==set(range(count))
    with (root/'inputs'/f'{name}.jsonl').open('x') as out:
        for i in range(count): print(json.dumps(rows[i]),file=out)
    print(name,len(rows))
PY
python stopping/online_common.py --data "$R/inputs/cal.jsonl" \
  --cal "$R/archive/runs/4b_long_cal" --out "$R/split" --seed 0
```

Expect 962 calibration, 300 old validation, 802 training and 160 old selection questions. Use only the 802 IDs for E2/E3. Keep the old 160 and 300 out of final claims.

## 3. Prepare fresh questions

Prefer the unused, overlap-filtered pool from the project's original long-data preparation. Check its provenance first. If unavailable, regenerate a new pool with [long_tasks.py](../../stopping/long_tasks.py) using the licensed source files, reference question lists for the overlap filter and exclusions for all previously used prompts. See `python stopping/long_tasks.py --help`. The current checkout lacks `data/long_full_all.jsonl`. Do not substitute historical validation data. Check related variants, source IDs and 8-gram overlap before splitting. The following block catches exact prompt duplication only.

```bash
test -s data/long_full_all.jsonl
python - <<'PY'
import os,json,pathlib,random,collections
p=pathlib.Path(os.environ['R'])/'inputs'
def read(file):
    return [json.loads(x) for x in file.open() if x.strip()]
def key(row):
    return json.dumps(row['prompt'],sort_keys=True)
seen={key(r) for f in ('cal','old_val') for r in read(p/(f+'.jsonl'))}
pool=collections.defaultdict(list)
for r in read(pathlib.Path('data/long_full_all.jsonl')):
    assert key(r) not in seen, 'Resolve duplicate prompts before continuing'
    seen.add(key(r))
    pool[r['domain']].append(r)
rng=random.Random(31415)
domains=['math','code','choice','constraint','tool']
for d in domains: rng.shuffle(pool[d])
splits={}
for name,counts in [('e0',[40,40,40,0,0]),('e1',[80,80,80,60,0]),
                    ('dev',[40]*5),('confirm',[60]*5)]:
    rows=[]
    for d,n in zip(domains,counts):
        assert len(pool[d])>=n,(name,d,len(pool[d]),n)
        rows.extend(pool[d][:n])
        del pool[d][:n]
    rng.shuffle(rows)
    splits[name]=rows
for name,rows in splits.items():
    with (p/(name+'.jsonl')).open('x') as f:
        for row in rows: print(json.dumps(row),file=f)
    print(name,len(rows))
PY
sha256sum "$R"/inputs/*.jsonl > "$R/inputs.sha256"
git rev-parse HEAD > "$R/commit.txt"
git diff > "$R/local.patch"
```

Expected counts are 120 / 300 / 200 / 300. Record untracked implementation files separately. Reserve confirmation. If the pool has too few unique tools or other questions, replenish that domain before running. For E1 sub-splits use 60/10/10 per 80 and 45/8/7 per 60 for fit/calibration/internal check in file order within each domain.

## 4. Check the RTX host

Use the working environment from the prior long run. For a fresh host review [setup.sh](../../chains/setup.sh) and the extra long-grader dependencies in [long_4b.sh](../../chains/long_4b.sh). Running the entire old chain would launch the historical pilot.

```bash
source .venv/bin/activate
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
python -c 'import torch,vllm,peft,transformers,math_verify; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()'
python -c 'from stopping.code_tasks import self_test; error=self_test(); assert not error,error'
python stopping/long_tasks.py --judge-timing | tee "$R/logs/judge.txt"
tail -1 "$R/logs/judge.txt" | grep -q '24/24 passed'
python -m pip freeze > "$R/packages.txt"
```

If the judge fails, try one worker and repeat both checks. Do not run sampled code outside the sandbox. Dry-run two questions before scaling. Confirm the snapshot is Qwen3-4B, then pin its revision for the campaign.

**Exit** — hashes and manifest saved, sandbox passes, split counts match. Proceed to [01](01-reader.md).

## 5. Handoff from the RTX to Perun

The RTX owns dataset preparation and the final record. Run sections 2 and 3 only once. Complete [01](01-reader.md) locally before booking F1. Prepare the revised trainers and smoke inputs on CPU while the RTX is busy.

1. Copy the exact code revision, including any untracked experiment modules, and only the required campaign files to the Perun checkout. Preserve repository-relative paths. Send `$R/inputs/`, `$R/inputs.sha256`, `$R/split/split.json`, `$R/e0/reader.json` and the manifest. Keep confirmation sealed until step 10. The full input folder allows the existing hash check to run on both hosts. Never regenerate splits on Perun. The paths in `split.json` must resolve from the project root. Copy archived calibration files only if an experiment reads them.
2. On Perun, use the working environment from the prior 4B online job. Check the project path, cache and partition against the [prior Slurm example](../../entropy_viz/entropy4b.sbatch). The example launches a different experiment. Use only its site settings. Restore section 1 variables in every job. Do not override Slurm's visible devices.
3. Before booking, check the [ledger](12-perun.md#budget-ledger). Request one H200 and only the time left in that stage. Use F6 for smoke jobs. Run the following inside a GPU allocation after activating the environment.

```bash
sha256sum -c "$R/inputs.sha256"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
python - <<'PY'
import os,json,pathlib,torch
root=pathlib.Path(os.environ['R'])
split=json.loads((root/'split/split.json').read_text())
assert len(split['training'])==802 and pathlib.Path(split['data']).is_file()
assert torch.cuda.device_count()==1 and 'H200' in torch.cuda.get_device_name(0)
assert torch.cuda.get_device_properties(0).total_memory >= 130 * 2**30
PY
python -c 'from stopping.code_tasks import self_test; error=self_test(); assert not error,error'
python stopping/long_tasks.py --judge-timing | tee "$R/logs/perun-judge.txt"
tail -1 "$R/logs/perun-judge.txt" | grep -q '24/24 passed'
python -m pip freeze > "$R/perun-packages.txt"
```

4. Match model and tokenizer revision, grader, sampler, precision and hashes. Run a small identical base smoke set on both hosts. Investigate systematic format or judge differences before comparing arms. Exact sampled text can differ across GPUs. Follow [09](09-selection.md) for base reuse and returning results. Keep credentials and environment secrets on their original host.
