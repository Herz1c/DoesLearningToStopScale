#!/bin/bash
#SBATCH --job-name=entropy4b
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=10:00:00
#SBATCH --output=slurm-%j.out
# Copy to the project base and submit from there: sbatch entropy4b.sbatch   (SMOKE=0 sbatch ... skips the smoke test)
set -u
BASE=${PERUN_BASE:?set PERUN_BASE to the project folder on the cluster}
cd "$BASE/repo" || exit 1
export HF_HOME=$BASE/hf_cache HF_TOKEN_PATH=$HOME/.hf_private/token PIP_CACHE_DIR=$BASE/pip_cache
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}     # everything is cached; an expired token makes even public lookups fail
export UV_CACHE_DIR=$BASE/uv_cache TMPDIR=$BASE/tmp TRITON_CACHE_DIR=$BASE/triton_cache XDG_CACHE_HOME=$BASE/xdg_cache
export PATH=$BASE/bin:$PATH
echo "=== job start $(date) on $(hostname)"
nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader
if [ "${SMOKE:-1}" = 1 ]; then
# smoke: 2 questions (one GSM8K, one GPQA), short cap, every stage; stops the job early on a bug
S=runs/entropy_smoke
rm -rf $S; mkdir -p $S
sed -n '1p;41p' data/entropy_4b.jsonl > $S/data.jsonl
R=$S DATA=$S/data.jsonl MAX_TOKENS=2048 VIEW=$S/view PACK=$S/pack.tar.gz bash entropy_viz/run.sh > $S/chain.log 2>&1
rc=$?; cat $S/chain.log
[ $rc -eq 0 ] || { echo "=== smoke FAILED"; for f in $S/*.log; do echo "--- $f"; tail -15 $f; done; exit 1; }
echo "=== smoke ok $(date)"
fi
bash entropy_viz/run.sh > entropy_4b.log 2>&1
rc=$?; cat entropy_4b.log
echo "=== exit $rc $(date)"
exit $rc
