#!/usr/bin/env bash
# One-time setup for the ThinkingCap comparison. Run on a machine with internet (the Perun login node is fine:
# nothing here uses a GPU), from the repository:
#
#     HF_TOKEN=hf_... bash tc_bench/chains/setup.sh
#
# Needs: a Hugging Face token whose account has accepted the terms of two gated repositories -
#   https://huggingface.co/datasets/Idavidrein/gpqa  and  https://huggingface.co/bottlecapai/ThinkingCap-Qwen3.8-27B
# Creates .venv_tc (vLLM 0.29.0, the version BottleCap used, plus the graders) and .venv_tau2 (τ²-bench v1.0.1, the
# release current at the ThinkingCap post; its own environment because its litellm pins clash with vLLM's),
# downloads the benchmarks into tc_bench/data and the base and ThinkingCap weights into HF_HOME, and checks that
# the code sandbox runs programs. Safe to run again; finished parts are skipped.
# Optional: VLLM_VERSION (default 0.29.0), SKIP_MODELS=1, ONLY="aime26,gpqa_diamond" (benchmarks to build).
# On the Terminal-Bench machine (Docker, one big card): TBENCH_HOST=1 bash tc_bench/chains/setup.sh - installs vLLM
# and Harbor only, downloads the two released models and merges our adapter here (needs checkpoints/27b/grpo).
set -u
cd "$(dirname "$0")/../.." || exit 1
ok() { echo "  OK    $*"; }
bad() { echo "  FAIL  $*"; FAILED=1; }
FAILED=0
export HF_HUB_ENABLE_HF_TRANSFER=0 NLTK_DATA=${NLTK_DATA:-$PWD/tc_bench/nltk_data}

if ! command -v uv > /dev/null; then
    [ -x .venv_uv/bin/uv ] || { python3 -m venv .venv_uv && .venv_uv/bin/pip install -q -U pip uv; }
    export PATH="$PWD/.venv_uv/bin:$PATH"
fi

echo "== environment .venv_tc (vLLM ${VLLM_VERSION:-0.29.0})"
[ -d .venv_tc ] || uv venv --python 3.12 --python-preference only-managed .venv_tc
uv pip install -q --python .venv_tc/bin/python "vllm==${VLLM_VERSION:-0.29.0}" huggingface_hub tokenizers pandas \
    pyarrow httpx numpy sympy regex loguru "antlr4-python3-runtime==4.11.*" nltk langdetect emoji syllapy \
    immutabledict absl-py && ok "packages" || bad "pip install into .venv_tc"
.venv_tc/bin/python - <<'PY' || FAILED=1
import json, vllm
from vllm.config import SpeculativeConfig
fields = set(getattr(SpeculativeConfig, "__dataclass_fields__", {})) or set(SpeculativeConfig.model_fields)
print(f"  vllm {vllm.__version__}; speculative config keys used: method, num_speculative_tokens, draft_sample_method")
missing = {"method", "num_speculative_tokens", "draft_sample_method"} - fields
if missing:
    print(f"  FAIL  this vLLM has no {missing} in SpeculativeConfig: the serve flags in serve.sh must change"); raise SystemExit(1)
PY
.venv_tc/bin/python -c "
import nltk
for r in ('punkt', 'punkt_tab', 'stopwords', 'averaged_perceptron_tagger_eng'):
    nltk.download(r, download_dir='$NLTK_DATA', quiet=True)
print('  OK    nltk data in $NLTK_DATA')"

if [ "${TBENCH_HOST:-0}" = 1 ]; then
    echo "== environment .venv_harbor (Harbor ${HARBOR_VERSION:-0.6.1})"
    [ -d .venv_harbor ] || uv venv --python 3.12 --python-preference only-managed .venv_harbor
    uv pip install -q --python .venv_harbor/bin/python "harbor==${HARBOR_VERSION:-0.6.1}" && ok "harbor" || bad "harbor install"
    docker info > /dev/null 2>&1 && ok "docker works for $(id -un)" || bad "docker does not work for $(id -un) (docker group?)"
    for m in "Qwen/Qwen3.8-27B 37561816e66b5b9153b1b64c10968c18c1e6f4a0" "bottlecapai/ThinkingCap-Qwen3.8-27B main"; do
        set -- $m
        .venv_tc/bin/python -c "from huggingface_hub import snapshot_download as s; print('  ', s('$1', revision='$2'))" || bad "download $1"
    done
    if [ ! -s checkpoints/27b/merged_grpo/model.safetensors.index.json ]; then
        [ -s checkpoints/27b/grpo/adapter_model.safetensors ] || bad "copy checkpoints/27b/grpo (the adapter) here first"
        .venv_tc/bin/python tc_bench/merge_adapter.py --adapter checkpoints/27b/grpo --out checkpoints/27b/merged_grpo || bad "merge"
    fi
    [ $FAILED = 0 ] && echo "SETUP OK (Terminal-Bench host)" || { echo "SETUP INCOMPLETE"; exit 1; }
    exit 0
fi

echo "== environment .venv_tau2 (τ²-bench v1.0.1)"
[ -d .venv_tau2 ] || uv venv --python 3.12 --python-preference only-managed .venv_tau2
[ -d tc_bench/tau2-bench ] || git clone -q --depth 1 --branch v1.0.1 https://github.com/sierra-research/tau2-bench tc_bench/tau2-bench
uv pip install -q --python .venv_tau2/bin/python -e tc_bench/tau2-bench && ok "tau2 $(.venv_tau2/bin/python -c 'import importlib.metadata as m; print(m.version("tau2"))')" \
    || bad "tau2 install"

echo "== benchmarks"
.venv_tc/bin/python tc_bench/build_data.py ${ONLY:+--only $ONLY} || bad "some benchmarks did not build (see above)"

if [ "${SKIP_MODELS:-0}" != 1 ]; then
    echo "== model weights (about 55 GB each)"
    for m in "Qwen/Qwen3.8-27B 37561816e66b5b9153b1b64c10968c18c1e6f4a0" "bottlecapai/ThinkingCap-Qwen3.8-27B main"; do
        set -- $m
        .venv_tc/bin/python -c "from huggingface_hub import snapshot_download as s; print('  ', s('$1', revision='$2'))" \
            || bad "download $1 (gated: accept its terms on huggingface.co, then set HF_TOKEN)"
    done
    .venv_tc/bin/python tc_bench/merge_adapter.py --check-mtp bottlecapai/ThinkingCap-Qwen3.8-27B \
        && ok "ThinkingCap has its MTP drafter and vision tower" \
        || bad "ThinkingCap checkpoint lacks MTP or vision weights: serve.sh would fail with MTP on"
fi

echo "== code sandbox (LiveCodeBench grading)"
.venv_tc/bin/python - <<'PY' && ok "sandbox runs programs" || bad "the sandbox does not work here: grade LiveCodeBench on a machine where bwrap works"
import json, sys
sys.path.insert(0, "tc_bench")
from grade import run_lcb
io = json.dumps({"inputs": ["2 3\n"], "outputs": ["5\n"], "fn_name": None})
good = run_lcb("a, b = map(int, input().split())\nprint(a + b)\n", io, 1)
wrong = run_lcb("a, b = map(int, input().split())\nprint(a - b)\n", io, 1)
assert good[0] is True and wrong[0] is False, (good, wrong)
PY

echo
[ $FAILED = 0 ] && echo "SETUP OK" || { echo "SETUP INCOMPLETE - see FAIL lines above"; exit 1; }
