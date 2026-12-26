#!/usr/bin/env bash
# Replacement job step within the already allocated recovery job.
set -Eeuo pipefail
umask 077
test "$SLURM_JOB_ID" = 212426
test "$(ps -o ppid= -p 3785410|xargs)" = 3785244
test "$(ps -o stat= -p 3785244|cut -c1)" = T
test "$(ps -o stat= -p 3785410|cut -c1)" = T
test ! -e checkpoints/stop_v3/e3b_retry/step19
kill -KILL 3785410
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export OPENBLAS_NUM_THREADS=1
R=runs/stop_v3
X=experiments/long_reasoning
cp "$R/logs/rl-212426.gpu.csv" "$R/logs/rl-212426.first.gpu.csv"
# The batch monitor continues sampling the original GPU. Keep these records separate.
sed 's/rl-[$]SLURM_JOB_ID/rl-worker-$SLURM_JOB_ID/g' "$X/rl_env.sh" > "$R/e3/env-worker.sh"
sed 's|source experiments/long_reasoning/rl_env.sh|source runs/stop_v3/e3/env-worker.sh|' "$X/rl_retry.sh" > "$R/e3/run-worker.sh"
if bash "$R/e3/run-worker.sh" H200 checkpoints/stop_v3/e3b; then
    echo "$(date -Is) replacement worker finished" > "$R/e3/worker-complete"
    kill -CONT 3785244
else
    echo "$(date -Is) replacement worker failed" > "$R/e3/worker-failed"
    kill -CONT 3785244
    exit 1
fi
