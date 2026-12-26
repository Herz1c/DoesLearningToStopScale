#!/usr/bin/env bash
# One unit of the ThinkingCap comparison, on the cards this job was given. Run by submit.sh through Slurm, or by
# hand on any machine with the environments from setup.sh:
#
#     bash tc_bench/chains/job.sh <model> <group>
#
#   model   base | ours | thinkingcap
#   group   math | gpqa_if | code | mcq | vision_lcr     one server on one card, generation only (common.py: GROUPS)
#           tau2                                       agent server on card 0, user simulator on card 1 (or an API)
#           tbench                                     Terminal-Bench 2.1 through Harbor (needs Docker, or Singularity)
#           smoke                                      2 questions x 1 seed of every static benchmark, 8k cap
#   (model "all") judge                                AA-LCR verdicts for every model (local judge on one card or API)
#   (model "all") grade                                grading and the report, CPU only
#   (model "ours") merge                               merge the adapter into full weights, CPU only
#
# Generation continues where it stopped: if a job hits its time limit, submit the same unit again.
# Environment: TC_THINKINGCAP / TC_OURS / TC_BASE (model paths), MAX_NUM_SEQS, GPU_MEMORY, TAU2_USER (local|api),
# JUDGE (local|api), TB_ENV (docker|singularity), TB_CONCURRENCY.
set -u
cd "$(dirname "$0")/../.." || exit 1
MODEL=$1 GROUP=$2
R=tc_bench/runs
mkdir -p $R/logs
source tc_bench/chains/serve.sh
trap stop_servers EXIT
export PYTHONUNBUFFERED=1 VLLM_USE_FLASHINFER_SAMPLER=0 NLTK_DATA=${NLTK_DATA:-$PWD/tc_bench/nltk_data}
stamp() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
path_of() { .venv_tc/bin/python -c "import sys; sys.path.insert(0, 'tc_bench'); from common import MODELS; print(MODELS['$1'])"; }
benches_of() { .venv_tc/bin/python -c "import sys; sys.path.insert(0, 'tc_bench'); from common import GROUPS; print(','.join(GROUPS['$1']))"; }
source .venv_tc/bin/activate || { echo "no .venv_tc: run tc_bench/chains/setup.sh first"; exit 1; }
stamp "job $MODEL / $GROUP on $(hostname), cards ${CUDA_VISIBLE_DEVICES:-all}"
nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader 2>/dev/null
echo "code at commit $(git rev-parse --short HEAD 2>/dev/null)"

case $GROUP in
merge)
    python tc_bench/merge_adapter.py --adapter checkpoints/27b/grpo --out "$(path_of ours)"
    ;;

math|gpqa_if|code|mcq|vision_lcr|smoke)
    if [ "$GROUP" = smoke ]; then
        BENCHES=aime26,hmmt_feb26,hmmt_nov25,gpqa_diamond,livecodebench,mmlu_pro,mmmlu,ifbench,realworldqa,aa_lcr
        EXTRA="--limit 2 --seeds 1 --cap 8192"
        export TC_RUNS=$PWD/tc_bench/runs_smoke R=tc_bench/runs_smoke; mkdir -p $R/logs
    else
        BENCHES=$(benches_of "$GROUP"); EXTRA=""
    fi
    start_server "$(path_of "$MODEL")" 8000 "${CUDA_VISIBLE_DEVICES:-0}" "$R/logs/serve_${MODEL}_$GROUP.log" || exit 1
    python tc_bench/generate.py --model "$MODEL" --benches "$BENCHES" $EXTRA; status=$?
    grep -a -E "throughput|Avg prompt|KV cache usage|Running:" "$R/logs/serve_${MODEL}_$GROUP.log" | tail -4
    if [ "$GROUP" = smoke ]; then        # grade what the smoke test made (no judge: AA-LCR is graded in the judge unit)
        stop_servers
        python tc_bench/grade.py --model "$MODEL" --benches "${BENCHES/,aa_lcr/}"
    fi
    exit $status
    ;;

tau2)
    set -- $(echo "${CUDA_VISIBLE_DEVICES:-0,1}" | tr ',' ' ')
    AGENT_CARD=$1 USER_CARD=${2:-}
    start_server "$(path_of "$MODEL")" 8000 "$AGENT_CARD" "$R/logs/serve_${MODEL}_tau2.log" || exit 1
    AGENT_ARGS='{"api_base": "http://127.0.0.1:8000/v1", "api_key": "none", "temperature": 1.0, "top_p": 0.95,
        "max_tokens": 65536, "extra_body": {"top_k": 20, "min_p": 0.0, "presence_penalty": 0.0,
        "chat_template_kwargs": {"reasoning_effort": "xhigh"}}}'
    if [ "${TAU2_USER:-local}" = api ]; then
        # τ²-bench's default user simulator; needs OPENAI_API_KEY and costs money (README: about $200-500 for 3 models)
        USER_LLM=${TAU2_USER_LLM:-gpt-4.1-2025-04-14} USER_ARGS='{"temperature": 0.0}'
    else
        # The base model without thinking, at τ²'s default user temperature, the same simulator for all three models
        [ -n "$USER_CARD" ] || { echo "tau2 with a local user simulator needs two cards"; exit 1; }
        SERVED=user start_server "$(path_of base)" 8001 "$USER_CARD" "$R/logs/serve_user_${MODEL}.log" || exit 1
        USER_LLM=openai/user
        USER_ARGS='{"api_base": "http://127.0.0.1:8001/v1", "api_key": "none", "temperature": 0.0,
            "extra_body": {"chat_template_kwargs": {"enable_thinking": false}}}'
    fi
    export TAU2_DATA_DIR=$PWD/tc_bench/tau2-bench/data
    files=()
    for domain in airline retail telecom; do
        stamp "tau2 $domain start"
        .venv_tau2/bin/tau2 run --domain $domain --task-split-name base --num-trials 8 \
            --agent-llm openai/tc --agent-llm-args "$AGENT_ARGS" --user-llm "$USER_LLM" --user-llm-args "$USER_ARGS" \
            --max-concurrency ${TAU2_CONCURRENCY:-64} --save-to "tc_${MODEL}_$domain" --auto-resume \
            > "$R/logs/tau2_${MODEL}_$domain.log" 2>&1 || { stamp "tau2 $domain FAILED"; tail -20 "$R/logs/tau2_${MODEL}_$domain.log"; }
        files+=("$TAU2_DATA_DIR/simulations/tc_${MODEL}_$domain.json")
    done
    python tc_bench/collect_agentic.py tau2 --model "$MODEL" "${files[@]}"
    ;;

tbench)
    # Terminus-2 under Harbor, 4 attempts per task, a three-hour agent budget per trial (ThinkingCap model card).
    start_server "$(path_of "$MODEL")" 8000 "${CUDA_VISIBLE_DEVICES:-0}" "$R/logs/serve_${MODEL}_tbench.log" || exit 1
    HARBOR=${HARBOR:-.venv_harbor/bin/harbor}
    JOBS=$PWD/$R/harbor
    mkdir -p "$JOBS"
    python - "$JOBS/config_$MODEL.json" <<PY
import json, sys
json.dump({
    "job_name": "tbench_$MODEL", "jobs_dir": "$JOBS", "n_attempts": 4,
    "n_concurrent_trials": int("${TB_CONCURRENCY:-8}"),
    "environment": {"type": "${TB_ENV:-docker}"},
    "datasets": [{"name": "terminal-bench/terminal-bench-2-1", "ref": "latest"}],
    "agents": [{"name": "terminus-2", "model_name": "openai/tc", "override_timeout_sec": 10800, "kwargs": {
        "api_base": "http://127.0.0.1:8000/v1", "temperature": 1.0,
        "model_info": {"max_input_tokens": 262144, "max_output_tokens": 253952,
                       "input_cost_per_token": 0.0, "output_cost_per_token": 0.0},
        "llm_call_kwargs": {"top_p": 0.95, "extra_body": {"top_k": 20, "min_p": 0.0, "presence_penalty": 0.0,
                            "chat_template_kwargs": {"reasoning_effort": "xhigh"}}}}}],
}, open(sys.argv[1], "w"), indent=1)
PY
    OPENAI_API_KEY=none "$HARBOR" run -c "$JOBS/config_$MODEL.json" -y > "$R/logs/tbench_$MODEL.log" 2>&1
    python tc_bench/collect_agentic.py tbench --model "$MODEL" "$JOBS/tbench_$MODEL"
    ;;

judge)
    # AA-LCR equality checker (v1.1 prompts) for every model's responses. JUDGE=api: the dataset's official checker
    # through an OpenAI-compatible API (set JUDGE_URL, JUDGE_MODEL, JUDGE_KEY). JUDGE=local (default): the base
    # model at reasoning effort low on this job's card - the same judge for all three models.
    if [ "${JUDGE:-local}" = local ]; then
        SERVED=judge MAX_NUM_SEQS=64 start_server "$(path_of base)" 8002 "${CUDA_VISIBLE_DEVICES:-0}" "$R/logs/serve_judge.log" || exit 1
        export JUDGE_URL=http://127.0.0.1:8002/v1 JUDGE_MODEL=judge
        export JUDGE_EXTRA='{"temperature": 0.0, "max_tokens": 32768, "chat_template_kwargs": {"reasoning_effort": "low"}}'
    fi
    for m in base ours thinkingcap; do
        [ -s $R/$m/aa_lcr/records.jsonl ] && python tc_bench/grade.py --model $m --benches aa_lcr
    done
    ;;

grade)
    for m in base ours thinkingcap; do
        benches=$(ls -d $R/$m/*/ 2>/dev/null | xargs -n1 basename | grep -v -E "^(aa_lcr|tau2|tbench2.1)$" | paste -sd,)
        [ -n "$benches" ] && python tc_bench/grade.py --model $m --benches "$benches"
    done
    python tc_bench/report.py --models ours,thinkingcap --json $R/report.json | tee $R/report.md
    ;;

*)
    echo "unknown group $GROUP"; exit 2
    ;;
esac
