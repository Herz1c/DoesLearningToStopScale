"""Settings shared by every part of the ThinkingCap comparison (tc_bench).

Everything here copies what BottleCap AI states for ThinkingCap-Qwen3.8-27B (blog post of 2026-09-22 and the
model card): vLLM 0.29.0 on one H200, bf16 weights and KV cache, a 262,144-token window, MTP speculative decoding
with k=3, reasoning effort xhigh (the chat template's default), temperature 1.0 / top_p 0.95 / top_k 20 /
min_p 0.0 for every model, the same seed counts and generation caps. What they do not state (prompts, judges,
user simulator) is chosen here and listed in tc_bench/README.md.
"""

import hashlib
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("TC_DATA", ROOT / "data"))
RUNS = Path(os.environ.get("TC_RUNS", ROOT / "runs"))

# Model labels -> what `vllm serve` loads. "ours" is the merged checkpoint written by merge_adapter.py.
MODELS = {
    "base": os.environ.get("TC_BASE", "Qwen/Qwen3.8-27B"),
    "ours": os.environ.get("TC_OURS", str(ROOT.parent / "checkpoints/27b/merged_grpo")),
    "thinkingcap": os.environ.get("TC_THINKINGCAP", "bottlecapai/ThinkingCap-Qwen3.8-27B"),
}
BASE_REVISION = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"     # the revision the 27B study trained on

MAX_MODEL_LEN = 262144
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
            "presence_penalty": 0.0, "repetition_penalty": 1.0}
REASONING_EFFORT = "xhigh"
SPECULATIVE = '{"method":"mtp","num_speculative_tokens":3,"draft_sample_method":"probabilistic"}'

# bench -> seeds (samples per question) and generation cap. 253,952 = 262,144 - 8,192 prompt room.
BENCHES = {
    "aime26":        {"seeds": 32, "cap": 253952, "questions": 30},
    "hmmt_feb26":    {"seeds": 16, "cap": 253952, "questions": 33},
    "hmmt_nov25":    {"seeds": 16, "cap": 253952, "questions": 30},
    "gpqa_diamond":  {"seeds": 16, "cap": 253952, "questions": 198},
    "livecodebench": {"seeds": 8,  "cap": 253952, "questions": 175},
    "mmlu_pro":      {"seeds": 1,  "cap": 253952, "questions": 12032},
    "mmmlu":         {"seeds": 1,  "cap": 253952, "questions": 10000},
    "ifbench":       {"seeds": 16, "cap": 253952, "questions": 300},
    "realworldqa":   {"seeds": 8,  "cap": 253952, "questions": 765},
    "aa_lcr":        {"seeds": 8,  "cap": 131072, "questions": 100},
}
AGENTIC = {
    "tau2":      {"seeds": 8, "cap": 65536, "questions": 278},     # per turn
    "tbench2.1": {"seeds": 4, "cap": None, "questions": 89},       # whatever the window leaves
}
ORDER = list(BENCHES) + list(AGENTIC)

# BottleCap's base-model mean total tokens per response at xhigh: used only to order requests (longest first,
# so the tail of a job is short) and for the cost estimate.
BASE_MEAN_TOKENS = {
    "aime26": 15673, "hmmt_feb26": 23225, "hmmt_nov25": 14454, "gpqa_diamond": 12776, "livecodebench": 28894,
    "mmlu_pro": 3729, "mmmlu": 1660, "ifbench": 8257, "realworldqa": 996, "aa_lcr": 2738,
    "tau2": 6435, "tbench2.1": 90557,
}

# Slurm jobs: benches that share one server (one GPU), sized to finish within a few hours for the base model.
GROUPS = {
    "math": ["aime26", "hmmt_feb26", "hmmt_nov25"],
    "gpqa_if": ["gpqa_diamond", "ifbench"],
    "code": ["livecodebench"],
    "mcq": ["mmlu_pro", "mmmlu"],
    "vision_lcr": ["realworldqa", "aa_lcr"],
}


def request_seed(bench, qid, seed):
    """A fixed sampling seed per (bench, question, seed index), the same for every model."""
    digest = hashlib.sha256(f"{bench}/{qid}/{seed}".encode()).hexdigest()
    return int(digest[:8], 16) & 0x7FFFFFFF
