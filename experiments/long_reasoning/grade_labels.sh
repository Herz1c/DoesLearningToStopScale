#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
cd "$(dirname "$0")/../.."
source .venv/bin/activate
export R=runs/stop_v3 PYTHONPATH=$PWD JUDGE_WORKERS=2 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
BASE_MODEL=$(cat "$R/model.txt")
export BASE_MODEL
sha256sum --quiet -c "$R"/{training,code,e2/archived,e0/reader}.sha256
folder=$R/e2
if [[ ${1:-} == --fresh ]]; then folder=$folder/fresh; fi
test ! -e "$folder/labels.sha256"
python -c 'from stopping.code_tasks import self_test; err=self_test(); assert not err,err'
python stopping/long_tasks.py --judge-timing | tee "$folder/judge.txt"
tail -1 "$folder/judge.txt" | grep -q '24/24 passed'
python -m experiments.long_reasoning.labels "$@"
sha256sum -c "$folder/labels.sha256"
date -Is > "$folder/labels.ok"
