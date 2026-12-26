#!/usr/bin/env bash
# One fresh supervised training/evaluation run. Arguments are arm, data file and loss.
set -Eeuo pipefail
umask 077
cd "$(dirname "$0")/../.."
export R=runs/stop_v3 C=checkpoints/stop_v3 JUDGE_WORKERS=2
export PYTHONUNBUFFERED=1 PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0
source .venv/bin/activate
BASE_MODEL=$(cat "$R/model.txt")
export BASE_MODEL
export ARM=$1 SPLIT=dev PROBES=0
data=$2
loss=$3
[[ "$ARM" =~ ^e2[a-d](_[a-z]+)?$ ]]
exec 9>"$R/rtx.lock"
flock -n 9 || exit 1
stage=preflight
status(){ echo "$(date -Is) $ARM $stage $1" | tee -a "$R/logs/supervised-status"; }
trap 'status "failed on line $LINENO"' ERR
status started
sha256sum --quiet -c "$R"/{inputs,training,protocol,code,dev/base/rollouts,e2/checkpoint,e2/extension}.sha256
test -s "$data"
test ! -e "$C/$ARM"
test ! -e "$R/dev/$ARM"
test ! -e "$R/logs/$ARM.log"
test "$BASE_MODEL" = "$(python -c 'import json;print(json.load(open("checkpoints/stop_v3/e2a/training_args.json"))["base_model"])')"
case "$loss" in
  equal) trainer=experiments.long_reasoning.weighted ;;
  mean) trainer=stopping.train_long ;;
  *) exit 2 ;;
esac
sha256sum "$data" > "$R/e2/$ARM.data.sha256"
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv -l 15 > "$R/logs/$ARM.gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
stage=training
status started
set -x
python -m "$trainer" --data "$data" --out "$C/$ARM" --epochs 2 --lr 0.0001 \
    --rank 16 --alpha 32 --batch 16 --max-length 40000 --seed 0 --save-every 20 | tee "$R/logs/$ARM.log"
python - "$C/$ARM" "$data" <<'PY'
from pathlib import Path
import math,sys,json
ck=Path(sys.argv[1])
a=json.loads((ck/"training_args.json").read_text())
s=json.loads((ck/"training_state.json").read_text())
n=sum(1 for _ in open(sys.argv[2]))
assert a["examples"]==n and s["step"]==s["steps"]==math.ceil(n*2/16)
PY
sha256sum "$C/$ARM/"{adapter_config.json,adapter_model.safetensors,training_args.json,training_state.json} > "$R/e2/$ARM.checkpoint.sha256"
status completed
stage=dev
status started
python stopping/long_rollouts.py --data "$R/inputs/dev.jsonl" --out "$R/dev/$ARM" \
  --adapter "$C/$ARM" --samples 4 --max-tokens 32768 --seed 44000 --wave 40 --judge-later
python -c 'from stopping.code_tasks import self_test; error=self_test(); assert not error,error'
python stopping/long_tasks.py --judge-timing | tee "$R/logs/$ARM.judge.txt"
tail -1 "$R/logs/$ARM.judge.txt" | grep -q '24/24 passed'
python stopping/readouts.py "$R/dev/$ARM" --regrade
python -m experiments.long_reasoning.reader verify --split dev --arm "$ARM"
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

test -s "$R/dev/$ARM.json"
test -s "$R/dev/$ARM.cost.json"
sha256sum "$R/dev/$ARM/rollouts.jsonl" "$R/dev/$ARM.json" "$R/dev/$ARM.cost.json" > "$R/e2/$ARM.dev.sha256"
status completed
date -Is > "$R/e2/$ARM.ok"
