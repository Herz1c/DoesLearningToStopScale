#!/usr/bin/env bash
# Entropy diagnostic on Qwen3-4B: base model and two adapters, per-token entropy next to forced answers at
# every paragraph boundary. One card. See entropy_viz/README.md.
#   data      20 GSM8K + 20 MATH-500 + 20 GPQA-Diamond             -> data/entropy_4b.jsonl
#   rollouts  2 per question for base, grpo, pilot_trace (32k cap) -> runs/entropy_4b/<model>/
#   forced    forced answers at the boundaries, 5 (trace, scorer) pairs -> runs/entropy_4b/forced/
#   score     per-token entropy for the same pairs               -> runs/entropy_4b/scores/
#   export    viewer data                                        -> entropy_viz/viewer/data/, entropy_4b_viewer.tar.gz
#
#     STAGES="data rollouts forced score export" bash entropy_viz/run.sh
# Adapters: checkpoints/4b_entropy/{grpo,pilot_trace} (4b/grpo and 4b_long/pilot_trace of the 4B box).
# Safe to start again: every stage resumes.
# Smoke test: R=runs/entropy_smoke DATA=<few rows> MAX_TOKENS=2048 VIEW=runs/entropy_smoke/view PACK=runs/entropy_smoke/pack.tar.gz
set -u
cd "$(dirname "$0")/.." || exit 1
source "${VENV:-.venv27}/bin/activate" || { echo "no environment"; exit 1; }
export BASE_MODEL=${BASE_MODEL:-Qwen/Qwen3-4B} PYTHONUNBUFFERED=1 VLLM_USE_FLASHINFER_SAMPLER=0
STAGES=${STAGES:-data rollouts forced score export}
R=${R:-runs/entropy_4b}
A=checkpoints/4b_entropy
DATA=${DATA:-data/entropy_4b.jsonl}
MAX_TOKENS=${MAX_TOKENS:-32768}
VIEW=${VIEW:-entropy_viz/viewer/data}
PACK=${PACK:-entropy_4b_viewer.tar.gz}
MODELS="base grpo pilot_trace"
PAIRS="base:base grpo:grpo pilot_trace:pilot_trace base:grpo base:pilot_trace"
mkdir -p $R
stamp() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
has() { [[ " $STAGES " == *" $1 "* ]]; }
fail() { stamp "FAILED: $1"; exit 1; }

if ! python -c "import math_verify, pandas, pyarrow, peft" 2>/dev/null; then
    python -m pip install --quiet "math-verify[antlr4_13_2]" pandas pyarrow peft || fail "install"
fi

if has data; then
    [ -s $DATA ] || python entropy_viz/build_data.py --out $DATA || fail "data"
fi
if has rollouts; then
    for m in $MODELS; do
        stamp "rollouts $m"
        extra=""; [ $m != base ] && extra="--adapter $A/$m"
        python stopping/long_rollouts.py --data $DATA --out $R/$m --samples 2 --max-tokens $MAX_TOKENS $extra \
            >> $R/rollouts_$m.log 2>&1 || fail "rollouts $m (see $R/rollouts_$m.log)"
        tail -1 $R/rollouts_$m.log
    done
fi
if has forced; then
    stamp "forced answers"
    python entropy_viz/forced.py --runs $R --adapters $A --pairs $PAIRS >> $R/forced.log 2>&1 || fail "forced (see $R/forced.log)"
fi
if has score; then
    stamp "entropy"
    python entropy_viz/score.py --runs $R --adapters $A --pairs $PAIRS >> $R/score.log 2>&1 || fail "score (see $R/score.log)"
fi
if has export; then
    stamp "export"
    rm -rf $VIEW
    python entropy_viz/export.py --runs $R --data $DATA --out $VIEW || fail "export"
    tar czf $PACK $VIEW $R/*.log $R/forced $DATA
    stamp "packed $PACK ($(du -h $PACK | cut -f1))"
fi
stamp "done"
