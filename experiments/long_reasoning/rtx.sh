#!/usr/bin/env bash
# Launch only the RTX stages for stop_v3. Run in tmux from a clean campaign copy.
set -Eeuo pipefail
umask 077
cd "$(dirname "$0")/../.."
export R=runs/stop_v3 C=checkpoints/stop_v3 JUDGE_WORKERS=2
export PYTHONUNBUFFERED=1 VLLM_USE_FLASHINFER_SAMPLER=0
export PYTHONPATH="$PWD" HF_HUB_OFFLINE=1
source .venv/bin/activate
mkdir -p "$R"/{logs,dev,e0} "$C"
exec 9>"$R/rtx.lock"
flock -n 9 || exit 1
stage=preflight
status() {
    echo "$(date -Is) $stage $1" | tee -a "$R/logs/status"
}
trap 'status "failed on line $LINENO"' ERR
status started
sha256sum -c "$R"/{inputs,training,protocol,code}.sha256
test ! -e "$R/e0/smoke/rollouts.jsonl"
test ! -e "$C/e2a"
test "$(wc -l < "$R/e2/original.jsonl")" -eq 1020
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
BASE_MODEL=$(python - <<'PY'
from huggingface_hub import snapshot_download
from evaluation.protocol import REVISIONS
print(snapshot_download("Qwen/Qwen3-4B", revision=REVISIONS["Qwen/Qwen3-4B"], local_files_only=True))
PY
)
export BASE_MODEL
echo "$BASE_MODEL" | tee "$R/model.txt"
python - <<'PY'
import os,torch,vllm,peft,transformers,math_verify,json
from pathlib import Path
from stopping.train_long import load_rows
from evaluation import chat
assert torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported()
assert '6000' in torch.cuda.get_device_name(0) and torch.cuda.get_device_properties(0).total_memory>90*2**30
p=Path(os.environ['R'])
s=json.loads((p/'split/split.json').read_text())
assert len(s['training'])==802 and len(s['selection'])==160
tok=transformers.AutoTokenizer.from_pretrained(os.environ['BASE_MODEL'])
for name in ['e0','dev']:
    assert all(len(chat.prompt_ids(tok,json.loads(line)['prompt']))<=8192 for line in (p/'inputs'/(name+'.jsonl')).open())
rows,dropped,cut=load_rows(p/'e2/original.jsonl',tok,40000)
close=chat.think_ids(tok)[1]
assert rows and not cut and all(r['stops'] is None for r in rows)
lengths=[len(r['ids'])-r['prompt_length'] for r in rows]
info=dict(kept=len(rows),dropped=dropped,tokens=sum(lengths),
          mean_close_share=sum(r['ids'][r['prompt_length']:].count(close)/n for r,n in zip(rows,lengths))/len(rows))
(p/'e2/stats.json').write_text(json.dumps(info,indent=2))
print(info)
PY
python -m pip freeze > "$R/packages.txt"
judge_check() {
    python -c 'from stopping.code_tasks import self_test; error=self_test(); assert not error,error' &&
    python stopping/long_tasks.py --judge-timing | tee "$R/logs/judge.txt" &&
    tail -1 "$R/logs/judge.txt" | grep -q '24/24 passed'
}
if ! judge_check; then
    export JUDGE_WORKERS=1
    judge_check || { status 'sandbox failed'; exit 1; }
fi
status passed
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv -l 15 > "$R/logs/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
rollout() {
    local split=$1 arm=$2 samples=$3 seed=$4
    shift 4
    stage=$split/$arm
    status started
    python stopping/long_rollouts.py --data "$R/inputs/$split.jsonl" --out "$R/$stage" \
      --samples "$samples" --max-tokens 32768 --seed "$seed" --wave 40 --judge-later "$@"
    python stopping/readouts.py "$R/$stage" --regrade
    python -m experiments.long_reasoning.reader verify --split "$split" --arm "$arm"
    status passed
}
set -x
rollout e0 smoke 2 41000 --limit 2
rollout e0 base 2 42000
stage=e0/reader
status started
python -m experiments.long_reasoning.reader generate
judge_check || { status 'sandbox failed'; exit 1; }
python -m experiments.long_reasoning.reader evaluate
sha256sum "$R/e0/"{reader.json,branches.jsonl,base/rollouts.jsonl} > "$R/e0/reader.sha256"
status completed
rollout dev base 4 44000
sha256sum "$R/dev/base/rollouts.jsonl" > "$R/dev/base/rollouts.sha256"
stage=e2a
status started
test ! -e "$C/e2a"
python stopping/train_long.py --data "$R/e2/original.jsonl" --out "$C/e2a" \
  --epochs 2 --lr 0.0001 --rank 16 --alpha 32 --batch 16 \
  --max-length 40000 --seed 0 --save-every 20 | tee "$R/logs/e2a.log"
test -s "$C/e2a/training_args.json"
sha256sum "$C/e2a/"{adapter_config.json,adapter_model.safetensors,training_args.json} > "$R/e2/checkpoint.sha256"
rollout dev e2a 4 44000 --adapter "$C/e2a"
export SPLIT=dev ARM=e2a PROBES=0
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

status completed
