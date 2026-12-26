#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
mkdir "$work/short" "$work/code"
extract() {
    tar -xzf "results_$1.tar.gz" -C "$2" --exclude='*.safetensors' --exclude='*.pt' --exclude='*.bin'
}
for archive in 4b_long 4b_online 27b_long 27b_long_cal 27b_reference 27b_step3; do
    extract "$archive" "$work"
done
extract 27b_long_cal_code "$work/code"
extract 27b_step2 "$work/short"
export OMP_NUM_THREADS=1
for script in audit contrast fresh; do
    python "analysis/long_audit/$script.py" "$work"
done
python analysis/long_audit/gpqa.py
python analysis/long_audit/figure.py
