#!/usr/bin/env bash
# Submits the ThinkingCap comparison to Slurm on Perun. Run on the login node from the repository, after setup.sh:
#
#     bash tc_bench/chains/submit.sh smoke [model]          # 2 questions x 1 seed of each benchmark, ~30 min, 1 card
#     bash tc_bench/chains/submit.sh all [models]           # everything below, with dependencies
#     bash tc_bench/chains/submit.sh unit <model> <group>   # one unit again (e.g. after a time limit)
#
# "all" submits: the adapter merge (CPU); for each model five one-card generation jobs and one two-card τ² job;
# the AA-LCR judge after every model's vision_lcr job; grading and the report (CPU) after everything.
# Terminal-Bench is not submitted here (it needs Docker): see README, or TB_ENV=singularity with unit <m> tbench.
# Models default to "base ours thinkingcap". Every unit continues where it stopped when submitted again.
set -u
cd "$(dirname "$0")/../.." || exit 1
BASE=${PERUN_BASE:?set PERUN_BASE to the project folder on the cluster}
LOGS=$BASE/tc_logs
mkdir -p "$LOGS"
PARTITION=${PARTITION:-gpu_short}

# submit <name> <gpus> <time> <dependency or ""> <job.sh arguments...>   -> prints the job id
submit() {
    local name=$1 gpus=$2 time=$3 dep=$4; shift 4
    local partition=$PARTITION resources="#SBATCH --gres=gpu:$gpus"
    [ "$gpus" = 0 ] && partition=${CPU_PARTITION:-cpu_short} && resources=""
    local cpus=$(( gpus == 0 ? 64 : 16 * gpus ))
    sbatch --parsable ${dep:+--dependency=$dep} <<EOF
#!/bin/bash
#SBATCH --job-name=tc_$name
#SBATCH --partition=$partition
$resources
#SBATCH --cpus-per-task=$cpus
#SBATCH --mem=$(( gpus == 0 ? 256 : 160 * gpus ))G
#SBATCH --time=$time
#SBATCH --output=$LOGS/%j_$name.out
BASE=$BASE
export HF_HOME=\$BASE/hf_cache PIP_CACHE_DIR=\$BASE/pip_cache UV_CACHE_DIR=\$BASE/uv_cache TMPDIR=\$BASE/tmp
export TRITON_CACHE_DIR=\$BASE/triton_cache XDG_CACHE_HOME=\$BASE/xdg_cache PATH=\$BASE/bin:\$PATH
export HF_HUB_OFFLINE=1        # everything was downloaded by setup.sh; a job never waits on the network
mkdir -p "\$TMPDIR"
cd $PWD
bash tc_bench/chains/job.sh $*
EOF
}

case ${1:-} in
smoke)
    id=$(submit "smoke_${2:-base}" 1 01:30:00 "" "${2:-base}" smoke)
    echo "smoke test: job $id - log $LOGS/${id}_smoke_${2:-base}.out"
    ;;
unit)
    gpus=1; [ "$3" = tau2 ] && gpus=2; [ "$3" = grade ] || [ "$3" = merge ] && gpus=0
    id=$(submit "${2}_$3" $gpus ${TIME:-24:00:00} "" "$2" "$3")
    echo "$2 / $3: job $id - log $LOGS/${id}_${2}_$3.out"
    ;;
all)
    MODELS=${2:-base ours thinkingcap}
    all=() lcr=()
    merge=""
    if [[ " $MODELS " == *" ours "* ]] && [ ! -s checkpoints/27b/merged_grpo/model.safetensors.index.json ]; then
        merge=$(submit merge 0 04:00:00 "" ours merge); echo "merge: job $merge"
    fi
    for model in $MODELS; do
        dep=""; [ "$model" = ours ] && [ -n "$merge" ] && dep="afterok:$merge"
        for group in math gpqa_if code mcq vision_lcr; do
            id=$(submit "${model}_$group" 1 ${TIME:-24:00:00} "$dep" "$model" "$group"); all+=("$id")
            [ "$group" = vision_lcr ] && lcr+=("$id")
            echo "$model / $group: job $id"
        done
        id=$(submit "${model}_tau2" 2 ${TIME:-24:00:00} "$dep" "$model" tau2); all+=("$id")
        echo "$model / tau2: job $id"
    done
    judge=$(submit judge 1 04:00:00 "afterany:$(IFS=:; echo "${lcr[*]}")" all judge); all+=("$judge")
    echo "AA-LCR judge: job $judge"
    grade=$(submit grade 0 08:00:00 "afterany:$(IFS=:; echo "${all[*]}")" all grade)
    echo "grading and report: job $grade -> tc_bench/runs/report.md"
    echo "logs in $LOGS; queue: squeue -u \$USER -o '%.10i %.24j %.8T %.10M %R'"
    ;;
*)
    sed -n 2,13p "$0"; exit 2
    ;;
esac
