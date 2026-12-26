#!/usr/bin/env bash
# Run on the laptop. Both SSH identities stay here. Poll once every two minutes.
set -Eeuo pipefail
umask 077
cd "$(dirname "$0")/../.."
R=runs/stop_v3
D=$R/setup
P=${PERUN_BASE:?set PERUN_BASE to the project folder on the cluster}/stop_v3
exec 8>"$R/relay.lock"
flock -n 8 || exit 1
common=(-o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 -o ServerAliveCountMax=3)
rtx() {
    ssh "${common[@]}" -i "$HOME/.ssh/id_ed25519_kinit" -o IdentitiesOnly=yes \
        -o UserKnownHostsFile="$D/rtx-hosts" -o StrictHostKeyChecking=yes "ubuntu@$(cat "$D/rtx-ip")" \
        "set -e; umask 077; cd DoesLearningToStopScale; $1"
}
perun() {
    ssh "${common[@]}" perun "set -e; umask 077; cd $P; $1"
}
log() { echo "$(date -Is) $*"; }
while true; do
    if ! ready=$(rtx "if test -s $R/dev/base/rollouts.sha256 && test -s $R/e0/reader.sha256; then echo ready; elif grep -q 'failed' $R/logs/status; then echo failed; else tail -1 $R/logs/status; fi"); then
        log 'RTX unreachable, retrying'; sleep 120; continue
    fi
    log "$ready"
    case "$ready" in
      failed) exit 1 ;;
      ready) break ;;
    esac
    sleep 120
done
paths="$R/e0/reader.json $R/e0/smoke/rollouts.jsonl $R/dev/base/rollouts.jsonl $R/dev/base/rollouts.sha256 $R/packages.txt $R/model.txt"
rtx "sha256sum --quiet -c $R/{inputs,code,protocol}.sha256 $R/e0/reader.sha256 $R/dev/base/rollouts.sha256 && sha256sum $paths > $R/handoff.sha256"
until rtx "tar czf - $paths $R/handoff.sha256" | perun "tar xzf - && sha256sum --quiet -c $R/handoff.sha256"; do
    log 'handoff interrupted, retrying'; sleep 120
done
log 'handoff verified'
while true; do
    if state=$(perun "python3 experiments/long_reasoning/submit.py"); then
        log "$state"
        case "$state" in
          DONE) break ;;
          HOLD|FAILED|CHECK_SUBMISSION) exit 1 ;;
          WAIT) ;;
          *) exit 2 ;;
        esac
    else
        log 'Perun check failed, retrying'
    fi
    sleep 120
done
results="$R/e1 $R/dev/e1 $R/dev/e1.json $R/dev/e1.cost.json $R/perun-packages.txt $R/ledger.json"
perun "find $results -type f -print0 | sort -z | xargs -0 sha256sum > $R/return.sha256"
until perun "tar czf - $results $R/return.sha256" | rtx "tar xzf - && sha256sum --quiet -c $R/return.sha256"; do
    log 'result transfer interrupted, retrying'; sleep 120
done
log 'E1 returned and verified'
