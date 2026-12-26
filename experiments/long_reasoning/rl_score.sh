#!/usr/bin/env bash
# One isolated H200 allocation for the RL extension.
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --output=runs/stop_v3/logs/slurm-%j.out
set -Eeuo pipefail
umask 077
export R=runs/stop_v3 C=checkpoints/stop_v3 JUDGE_WORKERS=2 PYTHONUNBUFFERED=1
export E=$R/e3 PYTHONPATH=$PWD HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 OPENBLAS_NUM_THREADS=1
if [[ $1 == F4 ]]; then
    device=H200
    start=$(date +%s)
    deadline=${SLURM_JOB_END_TIME:-$((start+21600))}
    source experiments/long_reasoning/rl_env.sh
    test -s "$E/F3.ok"
else
    test "$1" = RTX
    device=RTX
    source .venv/bin/activate
    BASE_MODEL=$(cat "$R/model.txt")
    export BASE_MODEL
    exec 9>"$R/rtx.lock"
    flock -w 600 9
    test -s "$E/F4.ok"
    python -c 'from stopping.code_tasks import self_test; err=self_test(); assert not err,err'
    python stopping/long_tasks.py --judge-timing | tee "$E/rtx.judge"
    tail -1 "$E/rtx.judge" | grep -q '24/24 passed'
fi
sha256sum --quiet -c "$E"/{F2,F3,score}.sha256 "$R"/{inputs,code,protocol,dev/base/rollouts}.sha256
done_count=0
for step in 50 20 30 40; do
    if [[ $device == H200 && $done_count -ge 2 ]]; then
        now=$(date +%s)
        projected=$(( (now-start)*8/done_count + 300 ))
        echo "$done_count complete, estimated total $projected seconds, allocation $((deadline-start)) seconds"
        if (( start+projected > deadline )); then break; fi
    fi
    for method in e3a e3b; do
        arm=${method}_step$step
        if [[ -s "$E/$arm.ok" ]]; then
            sha256sum --quiet -c "$E/$arm.sha256"
            continue
        fi
        test ! -e "$R/dev/$arm"
        began=$(date +%s)
        echo "$(date -Is) $device $arm starting"
        {
          python stopping/long_rollouts.py --data "$R/inputs/dev.jsonl" --out "$R/dev/$arm" \
            --adapter "$C/$method/step$step" --samples 4 --max-tokens 32768 --seed 44000 --wave 40 --judge-later
          python stopping/readouts.py "$R/dev/$arm" --regrade
          python -m experiments.long_reasoning.reader verify --split dev --arm "$arm"
          python stopping/long_validate.py "$R/dev/base" "$arm=$R/dev/$arm" --draws 10000 --out "$R/dev/$arm.json"
          python -m experiments.long_reasoning.rl_dev "$arm" "$device" "$began"
        } 2>&1 | tee "$R/logs/$arm.log"
        sha256sum "$R/dev/$arm/rollouts.jsonl" "$R/dev/$arm"{.json,.cost.json,.csv,.md,-contrasts.csv,-hazards.csv} \
            "$E/$arm.device.json" "$R/logs/$arm.log" > "$E/$arm.sha256"
        date -Is > "$E/$arm.ok"
        done_count=$((done_count+1))
    done
done
if [[ $device == H200 ]]; then
    echo "$done_count" > "$E/perun-count"
    date -Is > "$E/F4.ok"
else
    python -m experiments.long_reasoning.rl_dev combine
    date -Is > "$E/all.ok"
fi
