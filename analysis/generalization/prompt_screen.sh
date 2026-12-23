#!/usr/bin/env bash
# One round of the prompt-only screen on the RTX box, no training. Run in tmux from the repo root:
#     tmux new-session -d -s screen 'bash analysis/generalization/prompt_screen.sh r1 >> runs/prompt_screen/r1.log 2>&1'
# Needs runs/prompt_screen/<round>/arms.jsonl (prompt_screen.py prepare --round <round>). Start it again with the same
# command after a stop: finished waves and finished steps are kept. Optional: SEED, WAVE.
set -Eeuo pipefail
cd "$(dirname "$0")/../.."
S=runs/prompt_screen/${1:?round}
SEED=${SEED:-61000} WAVE=${WAVE:-198}
mkdir -p "$S/gen"
source .venv/bin/activate
export PYTHONUNBUFFERED=1 VLLM_USE_FLASHINFER_SAMPLER=0 PYTHONPATH="$PWD" HF_HUB_OFFLINE=1
export NO_LOCK=${NO_LOCK:-} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} JUDGE_WORKERS=2 GPU_WAIT=60
step=preflight
say() { echo "$(date -Is) $step $1" | tee -a "$S/status"; }
trap 'say "FAILED on line $LINENO"' ERR
source chains/gpu_wait.sh
one_chain "$S/.lock"
say started
sha256sum -c "$S/arms.sha256"
settle || { say "stopped: the GPU is in use by another program"; exit 1; }
BASE_MODEL=$(python - <<'PY'
from huggingface_hub import snapshot_download
from evaluation.protocol import REVISIONS
print(snapshot_download("Qwen/Qwen3-4B", revision=REVISIONS["Qwen/Qwen3-4B"], local_files_only=True))
PY
)
export BASE_MODEL
python - "$S/arms.jsonl" <<'PY'
import json, os, sys, transformers
from evaluation import chat
tok = transformers.AutoTokenizer.from_pretrained(os.environ["BASE_MODEL"])
longest = max(len(chat.prompt_ids(tok, json.loads(line)["prompt"])) for line in open(sys.argv[1]))
print("longest prompt", longest, "tokens")
assert longest <= 8192
PY
judge_check() {
    python -c 'from stopping.code_tasks import self_test; error=self_test(); assert not error,error' &&
    python stopping/long_tasks.py --judge-timing | tee "$S/judge.txt" && tail -1 "$S/judge.txt" | grep -q '24/24 passed'
}
judge_check || { export JUDGE_WORKERS=1; judge_check; } || { say "stopped: the program judge does not work here"; exit 1; }

step=smoke
if [ ! -e "$S/smoke/.done" ]; then
    say started
    python stopping/long_rollouts.py --data "$S/arms.jsonl" --out "$S/smoke" --samples 1 --max-tokens 1024 --limit 6 --judge-later
    test "$(wc -l < "$S/smoke/rollouts.jsonl")" -eq 6
    date > "$S/smoke/.done"
    say passed
fi

step=generate
if [ ! -e "$S/gen/.generated" ]; then
    settle || { say "stopped: the GPU is in use by another program"; exit 1; }
    say started
    python stopping/long_rollouts.py --data "$S/arms.jsonl" --out "$S/gen" --samples 1 --max-tokens 32768 \
        --seed "$SEED" --wave "$WAVE" --judge-later
    test "$(wc -l < "$S/gen/rollouts.jsonl")" -eq "$(wc -l < "$S/arms.jsonl")"
    date > "$S/gen/.generated"
    say passed
fi

step=judge
if [ ! -e "$S/gen/.judged" ]; then
    say started
    python stopping/readouts.py "$S/gen" --regrade
    date > "$S/gen/.judged"
    say passed
fi

step=all
say completed
