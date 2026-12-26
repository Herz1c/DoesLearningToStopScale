#!/usr/bin/env bash
# Runs only on the RTX after the control evaluations and checked handoff.
set -Eeuo pipefail
umask 077
R=runs/stop_v3
C=checkpoints/stop_v3
E=$R/e3
X=experiments/long_reasoning
work=$C/e3b_retry
n=$(cat "$E/retry-step")
[[ "$n" =~ ^[0-9]+$ ]] && (( n >= 18 && n <= 50 )) || exit 1
sha256sum --quiet -c "$E"/{continuation,retry,retry-bundle}.sha256
while [[ ! -s "$E/e3a.dev.ok" ]]; do
    if ! tmux has-session -t '=stop_v3_eval07' 2>/dev/null; then
        echo "Control evaluation interrupted. Verify existing outputs before resuming."
        test -s "$E/e3a.dev.ok"
    fi
    sleep 45
done
if (( n < 50 )); then
    source_path=$work/step$n
    if (( n == 18 )); then source_path=$work/original; fi
    bash "$X/rl_retry.sh" RTX "$source_path"
fi
(cd "$work/step50" && sha256sum --quiet -c state.sha256)
test ! -e "$C/e3b"
mkdir "$C/e3b"
cp "$work/step50/"{log.jsonl,training_args.json} "$C/e3b/"
for step in 20 30 40 50; do
    d=step$step
    mkdir "$C/e3b/$d"
    cp "$work/$d/"{adapter_config.json,adapter_model.safetensors} "$C/e3b/$d/"
done
.venv/bin/python -m experiments.long_reasoning.rl_retry_audit e3b
sha256sum "$C/e3b/"{training_args.json,log.jsonl,step{20,30,40,50}/{adapter_config.json,adapter_model.safetensors}} \
    "$E/e3b.training.csv" "$R/e3_comparison.csv" > "$E/F3-recovered.sha256"
date -Is > "$E/F3-recovered.ok"
bash "$X/rl_rtx_score.sh" e3b
