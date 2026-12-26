#!/usr/bin/env bash
# Submitted by the handoff script after the reader and dev manifests arrive.
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --output=runs/stop_v3/logs/slurm-%j.out
set -Eeuo pipefail
umask 077
BASE=${PERUN_BASE:?set PERUN_BASE to the project folder on the cluster}
cd "$BASE/stop_v3"
export R=runs/stop_v3 C=checkpoints/stop_v3 JUDGE_WORKERS=2
export HF_HOME=$BASE/hf_cache HF_HUB_OFFLINE=1 PIP_CACHE_DIR=$BASE/pip_cache UV_CACHE_DIR=$BASE/uv_cache
export TMPDIR=$BASE/tmp TRITON_CACHE_DIR=$BASE/triton_cache XDG_CACHE_HOME=$BASE/xdg_cache
export PATH=$BASE/bin:$PATH CPATH=$BASE/py_include/python3.11${CPATH:+:$CPATH}
export PYTHONUNBUFFERED=1 VLLM_USE_FLASHINFER_SAMPLER=0 PYTHONPATH=$PWD
source "$BASE/online4b/.venv/bin/activate"
export BASE_MODEL="$HF_HOME/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c"
test -e "$BASE_MODEL/config.json"
sha256sum --quiet -c "$R"/{inputs,protocol,code,controller,handoff}.sha256
sha256sum -c "$R/dev/base/rollouts.sha256"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
python - <<'PY'
import os,json,pathlib,torch
root=pathlib.Path(os.environ['R'])
split=json.loads((root/'split/split.json').read_text())
assert len(split['training'])==802 and pathlib.Path(split['data']).is_file()
assert torch.cuda.device_count()==1 and 'H200' in torch.cuda.get_device_name(0)
assert torch.cuda.get_device_properties(0).total_memory >= 130 * 2**30
assert json.loads((root/'e0/reader.json').read_text())['decision']=='pass'
PY
python -c 'from stopping.code_tasks import self_test; error=self_test(); assert not error,error'
python stopping/long_tasks.py --judge-timing | tee "$R/logs/perun-judge-$1.txt"
tail -1 "$R/logs/perun-judge-$1.txt" | grep -q '24/24 passed'
python -m pip freeze > "$R/perun-packages.txt"
case "$1" in
F6)
    python stopping/long_rollouts.py --data "$R/inputs/e0.jsonl" --out "$R/e0/perun-smoke" \
      --limit 2 --samples 2 --max-tokens 32768 --seed 41000 --judge-later
    python stopping/readouts.py "$R/e0/perun-smoke" --regrade
    python - <<'PY'
from experiments.long_reasoning.reader import *
qs=read(ROOT/"inputs/e0.jsonl")[:2]
a,b=[read(OUT/d/"rollouts.jsonl") for d in ("smoke","perun-smoke")]
for rows in (a,b):
    verify(rows,qs,2)
    print([(r["domain"],r["closed"],r["finished"],r["correct"],r["tokens"]) for r in rows])
for domain in {q["domain"] for q in qs}:
    for key in ("closed","finished","correct"):
        counts=[sum(r[key] for r in rows if r["domain"]==domain) for rows in (a,b)]
        assert abs(counts[0]-counts[1])<2,(domain,key,counts)
PY
    date -Is > "$R/e1/smoke.ok"
    exit 0 ;;
F1)
    test -s "$R/e1/smoke.ok" ;;
*) exit 2 ;;
esac
test ! -e "$R/e1/base"
python stopping/long_rollouts.py --data "$R/inputs/e1.jsonl" --out "$R/e1/base" \
  --samples 2 --seed 43000 --max-tokens 32768 --wave 40 --judge-later
python stopping/readouts.py "$R/e1/base" --regrade
test "$(wc -l < "$R/e1/base/rollouts.jsonl")" -eq 600
for stage in branch labels features; do
    python -m experiments.long_reasoning.controller "$stage"
done
sha256sum "$R/e1/"{features.jsonl,states.pt,targets.jsonl} > "$R/e1/features.sha256"
python -m experiments.long_reasoning.policy
sha256sum "$R/e1/"{weights.npz,policy.json} > "$R/e1/policy.sha256"
python -m experiments.long_reasoning.live generate
python -m experiments.long_reasoning.live grade
export SPLIT=dev ARM=e1 PROBES=1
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

date -Is > "$R/e1/dev.ok"
