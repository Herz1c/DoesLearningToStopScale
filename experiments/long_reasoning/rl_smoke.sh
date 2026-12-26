#!/usr/bin/env bash
# One isolated H200 allocation for the RL extension.
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --output=runs/stop_v3/logs/slurm-%j.out
set -Eeuo pipefail
source experiments/long_reasoning/rl_env.sh
case "$1" in
  F6A) arm=e3a; trainer=(stopping/train_laser.py --bonus 0) ;;
  F6B) arm=e3b; sha256sum --quiet -c "$E/train.sha256"; trainer=(-m experiments.long_reasoning.rl_train --bonus 0.05) ;;
  *) exit 2 ;;
esac
for seed in 0 6; do
    out="$C/${arm}_smoke"
    if [[ $seed != 0 ]]; then out="${out}_mixed"; fi
    test ! -e "$out"
    python "${trainer[@]}" --split "$R/split" --out "$out" --steps 1 --prompts 2 --group 8 \
      --max-tokens 32768 --vllm-memory 0.70 --max-seqs 256 --seed "$seed"
    python - "$out" <<'PY'
import json,sys,pathlib,torch
from safetensors.torch import load_file
p=pathlib.Path(sys.argv[1])
r,=map(json.loads,(p/"log.jsonl").read_text().splitlines())
assert r["step"]==1 and len(r["answers"])==16 and sum(r["buckets"].values())==2
assert all(0<n<=32768 for _,n in r["answers"])
assert (p/"step1/adapter_config.json").is_file()
w=load_file(p/"step1/adapter_model.safetensors")
assert w and all(torch.isfinite(x).all() for x in w.values())
changed=any(x.count_nonzero().item()>0 for k,x in w.items() if "lora_B" in k)
assert changed == (r["active"]>0)
print("active",r["active"],"nonzero B",changed,"trainer peak",r["peak_gib"])
if changed: (p/"update.ok").touch()
PY
    if [[ -f "$out/update.ok" ]]; then
        sha256sum "$out"/{training_args.json,log.jsonl,step1/adapter_model.safetensors} > "$E/$1.sha256"
        date -Is > "$E/$1.ok"
        exit 0
    fi
    echo "Inactive groups at seed $seed"
done
exit 1
