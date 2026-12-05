#!/usr/bin/env bash
# The two registered candidates for long reasoning on the Qwen3-4B test bed (PREREGISTRATION.md, "Next method on
# the test bed: two candidates"), in one chain:
#   0. split    the calibration questions into the selection set and the training questions; caps     -> runs/4b_online
#   1. per candidate (A = laser, B = dpo):
#        train      stopping/train_laser.py (50 steps) / stopping/train_online_dpo.py (8 rounds)   -> checkpoints/4b_online/<name>
#        selection  the checkpoints of A after steps 20, 30, 40, 50 / of B after rounds 2, 4, 6, 8 on the 160
#                   selection questions (4 rollouts), against the base's calibration rollouts; the passing one with
#                   the largest saving is chosen; none passing = the candidate fails, no validation
#        validation the chosen checkpoint once on the 300 validation questions, against the base rollouts of the
#                   replication (runs/4b_long/val/base); the rule decides
#   2. the winner: the passing candidate with the larger saving
#   3. held-out lengths: every passing candidate trained again on the training questions whose base thinking is
#      below 8 000 tokens, chosen and validated the same way (it passes if the rule holds, i.e. every bucket too)
#
#     nohup bash chains/online_4b.sh >> online_4b.log 2>&1 &        # or inside tmux
#     tail -f online_4b.log
#
# Needs: the folder of the 4B replication as it was left (runs/4b_long_cal with rollouts and readouts,
# runs/4b_long/val/base), data/long_cal_all.jsonl and data/long_val_all.jsonl, the environment .venv.
# One card does the candidates one after the other; with GPUS="0 1" each candidate gets its own card.
# Safe to stop and start again with the same command: finished parts are skipped, training continues from its
# last step or round.
# Optional environment: GPUS="0"; JUDGE_WORKERS=2; BASE_MODEL with TAG; VENV=none; NO_LOCK=1; SANDBOX=user;
# VLLM_MEMORY (share of the card for the engine while training; default by card size: 0.70 from 130 GiB, as one
# H200, 0.55 from 90 GiB, else 0.45 - the trainer needs ~31 GiB at 34k tokens, measured 0.52 GiB per 1k tokens);
# MAX_SEQS (answers generated at once, default 256). For a plumbing test only:
# MAX_TOKENS, CAL, CAL_DATA, VAL_DATA, VAL_BASE, LASER_ARGS, DPO_ARGS, SEL_LASER, SEL_DPO, SAMPLES, HELD_BELOW.
# At the end (or at a stop) it packs results_4b_online.tar.gz - send that back.
cd "$(dirname "$0")/.." || exit 1
export VENV=${VENV:-.venv}
[ "$VENV" = none ] || source "$VENV/bin/activate" || { echo "no environment: run chains/setup.sh first"; exit 1; }
export BASE_MODEL=${BASE_MODEL:-Qwen/Qwen3-4B} PYTHONUNBUFFERED=1 VLLM_USE_FLASHINFER_SAMPLER=0
TAG=${TAG:-4b}
export JUDGE_WORKERS=${JUDGE_WORKERS:-2}
MAX_TOKENS=${MAX_TOKENS:-32768}
CAL=${CAL:-runs/${TAG}_long_cal}
CAL_DATA=${CAL_DATA:-data/long_cal_all.jsonl}
VAL_DATA=${VAL_DATA:-data/long_val_all.jsonl}
VAL_BASE=${VAL_BASE:-runs/${TAG}_long/val/base}
MAX_SEQS=${MAX_SEQS:-256}
SAMPLES=${SAMPLES:-4}
HELD_BELOW=${HELD_BELOW:-8000}
SEL_LASER=${SEL_LASER:-"step20 step30 step40 step50"}
SEL_DPO=${SEL_DPO:-"round2 round4 round6 round8"}
R=runs/${TAG}_online
C=checkpoints/${TAG}_online
PACK=results_${TAG}_online
LOG=online_${TAG}
set -- ${GPUS:-0}
GA=$1 GB=${2:-$1}
[ "$GA" != "$GB" ] && N=2 || N=1
if [ -z "$VLLM_MEMORY" ]; then
    card=$(nvidia-smi -i $GA --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
    VLLM_MEMORY=0.45
    [ "${card:-0}" -ge 92000 ] && VLLM_MEMORY=0.55
    [ "${card:-0}" -ge 133000 ] && VLLM_MEMORY=0.70
fi
mkdir -p $R $C
stamp() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
source chains/gpu_wait.sh

# step <label> <file that proves the part is done> <log> <command...>; two tries
step() {
    local label=$1 proof=$2 log=$3 start attempt; shift 3
    if [ -s "$proof" ]; then stamp "$label: already done, skipped"; return 0; fi
    stamp "$label start${CUDA_VISIBLE_DEVICES:+ (GPU $CUDA_VISIBLE_DEVICES)}"
    start=$(date +%s)
    for attempt in 1 2; do
        [ -n "$CUDA_VISIBLE_DEVICES" ] && settle
        "$@" >> "$log" 2>&1 < /dev/null
        [ -s "$proof" ] && break
        [ $attempt -eq 1 ] && stamp "$label: first try failed, trying once more (details in $log)"
    done
    if [ -s "$proof" ]; then stamp "$label done in $(( ($(date +%s) - start) / 60 )) min"; return 0; fi
    stamp "$label FAILED - last lines of $log:"; tail -8 "$log"; return 1
}
marked() { local marker=$1; shift; "$@" && date > "$marker"; }
finish() {
    for f in $R/sel_*.txt $R/val_*.txt $R/final.txt $R/held_*.txt; do
        [ -s $f ] && { echo; echo "== $f"; grep -a "^overall\|PASS\|^winner\|^==\|bucket" $f; }
    done
    tar czf $PACK.tar.gz --exclude="optimizer.pt" --exclude="latest" --exclude="*.before" \
        $R $C $LOG*.log 2>/dev/null
    stamp "$1 - send back $PACK.tar.gz ($(du -h $PACK.tar.gz | cut -f1))"
    exit "${2:-0}"
}
stop() { finish "STOPPED at: $1 (fix or report it, then start the same command again)" 1; }

# rollouts <dir> <data> <adapter>: 4 rollouts per question, programs judged once the engine is gone
rollouts() {
    mkdir -p $1
    step "rollouts $1" $1/.done $1.log marked $1/.done python stopping/long_rollouts.py --data $2 --out $1 \
        --samples $SAMPLES --max-tokens $MAX_TOKENS --wave 2000 --max-seqs $MAX_SEQS --judge-later --adapter $3 || return 1
    step "programs of $1 judged" $1/.judged $1/judge.log marked $1/.judged python stopping/readouts.py $1 --regrade
}

# candidate <name> <script> <checkpoints to judge> <adapter folder> <report suffix> <extra training args...>
candidate() {
    local name=$1 script=$2 points=$3 out=$4 suffix=$5; shift 5
    step "training $name$suffix" $out/training_args.json $R/train_$name$suffix.log \
        python stopping/$script --split $R --out $out --max-tokens $MAX_TOKENS --vllm-memory $VLLM_MEMORY         --max-seqs $MAX_SEQS "$@" || return 1
    local list="" p
    for p in $points; do
        rollouts $R/sel/$name$suffix/$p $R/selection.jsonl $out/$p || return 1
        list="$list $p=$R/sel/$name$suffix/$p"
    done
    python stopping/long_validate.py $R/sel_base $list --out $R/sel_$name$suffix.json 2>&1 | grep -a -v -i warn > $R/sel_$name$suffix.txt
    local chosen; chosen=$(python -c "import json; print(json.load(open('$R/sel_$name$suffix.json'))['winner'])")
    stamp "$name$suffix: selection set chooses $chosen"
    if [ "$chosen" = none ]; then
        echo "none" > $R/chosen_$name$suffix; stamp "$name$suffix FAILS at the selection set (no validation, as registered)"; return 0
    fi
    echo "$chosen" > $R/chosen_$name$suffix
    rollouts $R/val/$name$suffix $VAL_DATA $out/$chosen || return 1
    python stopping/long_validate.py $VAL_BASE $name$suffix=$R/val/$name$suffix --out $R/val_$name$suffix.json 2>&1 \
        | grep -a -v -i warn > $R/val_$name$suffix.txt
    grep -a "^overall\|PASS\|bucket" $R/val_$name$suffix.txt
}
lane_laser() { candidate laser train_laser.py "$SEL_LASER" $C/laser "" $LASER_ARGS; }
lane_dpo() { candidate dpo train_online_dpo.py "$SEL_DPO" $C/dpo "" $DPO_ARGS; }
lane_laser_held() { candidate laser train_laser.py "$SEL_LASER" $C/laser_held _held --max-base-thinking $HELD_BELOW $LASER_ARGS; }
lane_dpo_held() { candidate dpo train_online_dpo.py "$SEL_DPO" $C/dpo_held _held --max-base-thinking $HELD_BELOW $DPO_ARGS; }
lanes() {   # lanes <A> <B>: side by side on two cards, one after the other on one
    if [ $N -eq 2 ]; then
        ( export CUDA_VISIBLE_DEVICES=$GA; "lane_$1" ) >> $LOG.gpu$GA.log 2>&1 &
        local a=$!
        ( export CUDA_VISIBLE_DEVICES=$GB; "lane_$2" ) >> $LOG.gpu$GB.log 2>&1 &
        local b=$!
        wait $a; local sa=$?; wait $b; local sb=$?
        grep -h -a "^\[" $LOG.gpu$GA.log $LOG.gpu$GB.log 2>/dev/null | sort | tail -12
        return $(( sa || sb ))
    fi
    ( export CUDA_VISIBLE_DEVICES=$GA; "lane_$1" && "lane_$2" )
}

one_chain $R/.online.lock
stamp "online candidates on $BASE_MODEL: cards $GA $GB, cap $MAX_TOKENS tokens, engine share $VLLM_MEMORY, $MAX_SEQS at once"
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader
echo "code at commit $(git rev-parse --short HEAD 2>/dev/null)"
ls $CAL/rollouts*.jsonl > /dev/null 2>&1 || stop "$CAL/rollouts*.jsonl are missing (the replication's calibration folder)"
ls $CAL/readouts*.jsonl > /dev/null 2>&1 || stop "$CAL/readouts*.jsonl are missing (the replication's calibration folder)"
ls $VAL_BASE/rollouts*.jsonl > /dev/null 2>&1 || stop "$VAL_BASE is missing (the replication's validation rollouts of the base model)"
[ -s $CAL_DATA ] && [ -s $VAL_DATA ] || stop "$CAL_DATA or $VAL_DATA is missing"
sandbox=$(python -c "import sys; sys.path.insert(0, '.'); from stopping.code_tasks import self_test; print(self_test() or 'OK')" 2>&1 | tail -1)
echo "code sandbox self-test: $sandbox"
python stopping/long_tasks.py --judge-timing 2>&1 | grep -a "judge timing" | tee $R/judge_timing.txt
grep -a "judge timing" $R/judge_timing.txt | tail -1 | grep -q "24/24 passed" || stop "the code judge fails trivial programs with $JUDGE_WORKERS workers (try JUDGE_WORKERS=1)"

step "split and caps" $R/split.json $R/split.log python stopping/online_common.py --data $CAL_DATA --cal $CAL --out $R \
    || stop "split"
cat $R/split.log | grep -a -v -i warn | tail -2

stamp "candidates: A (laser) and B (dpo)"
lanes laser dpo || stop "a candidate's training, selection or validation (see $LOG.gpu*.log or above)"
list=""
for name in laser dpo; do
    [ "$(cat $R/chosen_$name 2>/dev/null)" != none ] && [ -s $R/val_$name.json ] && list="$list $name=$R/val/$name"
done
if [ -n "$list" ]; then
    python stopping/long_validate.py $VAL_BASE $list --out $R/final.json 2>&1 | grep -a -v -i warn > $R/final.txt
    WINNER=$(python -c "import json; print(json.load(open('$R/final.json'))['winner'])")
else
    WINNER=none; echo "winner: none (no candidate passed the selection set)" > $R/final.txt
fi
stamp "winner on the validation questions: $WINNER"
[ "$WINNER" = none ] && finish "STOPPED BY THE RULE: neither candidate passes (this is a result, not an error)"

passing=$(python -c "import json; r=json.load(open('$R/final.json')); print(' '.join(n for n, c in r['candidates'].items() if c['passed']))")
stamp "held-out lengths for: $passing (trained only on questions with base thinking below $HELD_BELOW tokens)"
set -- $passing
if [ $# -eq 2 ]; then lanes laser_held dpo_held || stop "held-out lengths"
else ( export CUDA_VISIBLE_DEVICES=$GA; "lane_$1_held" ) || stop "held-out lengths ($1)"; fi
for name in $passing; do
    if [ -s $R/val_${name}_held.json ]; then
        stamp "held-out lengths, $name: $(python -c "import json; print('PASSES' if json.load(open('$R/val_${name}_held.json'))['winner'] != 'none' else 'DOES NOT PASS')")"
    else
        stamp "held-out lengths, $name: DOES NOT PASS (no checkpoint passed the selection set)"
    fi
done
finish "ALL DONE"
