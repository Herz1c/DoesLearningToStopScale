#!/usr/bin/env bash
# Independent of the training queue. Nothing here takes a GPU lock or starts training.
set -Eeuo pipefail
umask 077
cd "$(dirname "$0")/../.."
source .venv/bin/activate
export R=runs/stop_v3 PYTHONPATH=$PWD OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
e=$R/e2
exec 8>"$e/reports.lock"
flock -n 8 || exit 1
report(){
    local out=$1 stem=$2
    shift 2
    if [[ -s "$out/$stem.reported" ]]; then return; fi
    echo "$(date -Is) reporting $stem"
    python -m experiments.long_reasoning.results "$out" "$stem" "$@"
    date -Is > "$out/$stem.reported"
}
sha256sum --quiet -c "$e/report.sha256" "$R/dev/base/rollouts.sha256"
grep 'dev/e2a/rollouts.jsonl$' "$R/overnight.sha256" | sha256sum --quiet -c -
report "$R/dev" e2a e2a
while :; do
    if [[ -s "$R/relay/return.received" && ! -s "$R/dev/e1.reported" && ! -s "$R/dev/e1.missing" ]]; then
        if [[ -s "$R/e1/dev.ok" && -s "$R/dev/e1.json" ]]; then
            report "$R/dev" e1 e1
        else
            echo "$(date -Is) controller returned without a dev marker"
            date -Is > "$R/dev/e1.missing"
        fi
    fi
    for a in e2b e2c e2d e2a_matched e2b_matched e2a_fresh e2c_fresh; do
        if [[ -s "$e/$a.ok" && ! -s "$R/dev/$a.reported" ]]; then
            sha256sum --quiet -c "$e/$a.dev.sha256"
            report "$R/dev" "$a" "$a"
        fi
    done
    if [[ -s "$R/dev/e2b.reported" ]]; then report "$e" original-pair e2a e2b; fi
    if [[ -s "$e/matched.ok" && -s "$R/dev/e2b_matched.reported" ]]; then
        report "$e" factorial e2a_matched e2b_matched e2c e2d
    fi
    if [[ -s "$e/queue.ok" && -s "$R/dev/e2c_fresh.reported" ]]; then
        report "$e/fresh" sensitivity e2a_fresh e2c_fresh
        if [[ -s "$R/dev/e1.reported" || -s "$R/dev/e1.missing" ]]; then break; fi
    fi
    sleep 60
done
