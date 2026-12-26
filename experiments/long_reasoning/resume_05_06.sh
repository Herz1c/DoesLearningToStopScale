#!/usr/bin/env bash
# Keep the signed originals intact. Only change GPU lock handling during a handoff.
set -Eeuo pipefail
umask 077
cd "$(dirname "$0")/../.."
e=runs/stop_v3/e2
src=experiments/long_reasoning
sha256sum --quiet -c "$e"/{queue,extension,recovery}.sha256
# At this depth the original relative path to the repository root still resolves.
runner=runs/stop_v3/arm_wait.sh
tmp=$(mktemp runs/stop_v3/arm_wait.XXXXXX)
trap 'rm -f "$tmp"' EXIT
sed -e 's/^flock -n 9 || exit 1$/echo "$(date -Is) $ARM waiting for RTX lock"\nflock -w 600 9 || { echo "GPU lock timed out for $ARM" >\&2; exit 1; }/' \
    -e '/^nvidia-smi /s/ -l 15 / -l 15 9>\&- 8>\&- /' "$src/arm.sh" > "$tmp"
grep -q '^flock -w 600 9 ' "$tmp"
grep -q '^nvidia-smi .*9>&- 8>&-' "$tmp"
bash -n "$tmp"
if [[ -f "$runner" ]]; then cmp "$runner" "$tmp"; else mv -n "$tmp" "$runner"; fi
# Use the original queue, including the .ok and hash checks on completed runs.
queue="$src/queue_05_06.sh"
script=$(sed 's|bash "$src/arm.sh"|bash "runs/stop_v3/arm_wait.sh"|' "$queue")
grep -q 'bash "runs/stop_v3/arm_wait.sh"' <<< "$script"
bash -c "$script" "$queue" "$@"
