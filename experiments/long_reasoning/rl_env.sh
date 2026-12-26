#!/usr/bin/env bash
# One isolated H200 allocation for the RL extension.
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
export E=$R/e3 X=experiments/long_reasoning
sha256sum --quiet -c "$R"/{inputs,protocol,code,controller,dev/base/rollouts}.sha256 "$E/smoke.sha256"
test -s "$R/e1/dev.ok"
test -s "$E/protocol.md"
python - <<'PY'
import os,torch,json,pathlib
p=pathlib.Path(os.environ["R"])
s=json.loads((p/"split/split.json").read_text())
assert len(set(s["training"]))==802 and not set(s["training"]) & set(s["selection"])
assert s["data"]==str(p/"inputs/cal.jsonl")
assert torch.cuda.device_count()==1 and "H200" in torch.cuda.get_device_name(0)
assert torch.cuda.get_device_properties(0).total_memory >= 130 * 2**30
PY
nvidia-smi --query-gpu=timestamp,name,memory.used,utilization.gpu --format=csv -l 15 > "$R/logs/rl-$SLURM_JOB_ID.gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
python -c 'from stopping.code_tasks import self_test; err=self_test(); assert not err,err'
python stopping/long_tasks.py --judge-timing | tee "$R/logs/rl-$SLURM_JOB_ID.judge"
tail -1 "$R/logs/rl-$SLURM_JOB_ID.judge" | grep -q '24/24 passed'
