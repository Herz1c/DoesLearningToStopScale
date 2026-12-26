#!/usr/bin/env bash
# Run in a separate RTX tmux session. Each completed arm has its own checkpoint and dev hashes.
set -Eeuo pipefail
umask 077
cd "$(dirname "$0")/../.."
source .venv/bin/activate
export R=runs/stop_v3 PYTHONPATH=$PWD HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 VLLM_USE_FLASHINFER_SAMPLER=0
BASE_MODEL=$(cat "$R/model.txt")
export BASE_MODEL
e=$R/e2
src=experiments/long_reasoning
exec 8>"$e/queue.lock"
flock -n 8 || exit 1
stage=preflight
status(){ echo "$(date -Is) queue $stage $1" | tee -a "$R/logs/supervised-status"; }
trap 'status "failed on line $LINENO"' ERR
verify(){
    sha256sum --quiet -c "$e"/{queue,extension,archived,labels}.sha256 "$R"/{training,e0/reader}.sha256
    test -s "$e/labels.ok"
    python - "$1" <<'PY'
import hashlib, json, sys
from pathlib import Path
p=Path(sys.argv[1])
m=json.loads((p/"labels.json").read_text())
keys=[]
for tag in ["original","conservative"]:
    with open(m[tag]) as f:
        keys.append([json.loads(line)["key"] for line in f])
assert keys[0]==keys[1] and len(set(keys[0]))==len(keys[0])==m["rows"]
assert hashlib.sha256(json.dumps(keys[0]).encode()).hexdigest()==m["key_sha256"]
assert m["original"]==str(p/"matched.jsonl") and m["conservative"]==str(p/"conservative.jsonl")
if p.name=="e2":
    assert m["rows"]==1018 and len(m["exclusions"])==2
PY
}
checked(){
    local arm=$1 data=$2
    test -s "$e/$arm.ok"
    sha256sum --quiet -c "$e/$arm".{dev,checkpoint,data}.sha256
    sha256sum "$data" | cmp - "$e/$arm.data.sha256"
}
run_arm(){
    local arm=$1 data=$2 loss=$3
    stage=$arm
    verify "$e"
    if [[ $data == "$e/fresh/"* ]]; then sha256sum --quiet -c "$e/fresh/labels.sha256"; fi
    if [[ ! -s "$e/$arm.ok" ]]; then
        status launching
        bash "$src/arm.sh" "$arm" "$data" "$loss" >> "$R/logs/$arm.queue.log" 2>&1
    fi
    checked "$arm" "$data"
    status verified
}
verify "$e"
if (( $# )); then test "$1" = --check; exit 0; fi
stage=waiting-for-04
status started
while [[ ! -s "$e/e2b.ok" ]]; do
    if ! tmux has-session -t '=stop_v3_04' 2>/dev/null; then
        test -s "$e/e2b.ok"
        break
    fi
    sleep 30
done
flock -w 120 "$R/rtx.lock" true
checked e2b "$e/original.jsonl"
run_arm e2c "$e/conservative.jsonl" mean
run_arm e2d "$e/conservative.jsonl" equal
run_arm e2a_matched "$e/matched.jsonl" mean
run_arm e2b_matched "$e/matched.jsonl" equal
cmp "$e/e2c.data.sha256" "$e/e2d.data.sha256"
cmp "$e/e2a_matched.data.sha256" "$e/e2b_matched.data.sha256"
stage=matched
status complete
date -Is > "$e/matched.ok"
stage=fresh
if [[ ! -s "$e/fresh/labels.ok" ]]; then
    status sampling
    if [[ ! -s "$e/fresh/draws.ok" ]]; then
        flock -w 120 "$R/rtx.lock" python -m experiments.long_reasoning.fresh_draws
        test "$(wc -l < "$e/fresh/answers.jsonl")" = 656
        date -Is > "$e/fresh/draws.ok"
    fi
    bash "$src/grade_labels.sh" --fresh
fi
sha256sum --quiet -c "$e/fresh/labels.sha256"
verify "$e/fresh"
run_arm e2a_fresh "$e/fresh/matched.jsonl" mean
run_arm e2c_fresh "$e/fresh/conservative.jsonl" mean
stage=all
status complete
date -Is > "$e/queue.ok"
