"""What the scripts of "short chains, long tests" share (SHORT_CHAINS.md): Qwen3.5-4B, 1,000 to 100,000 thinking tokens.

Files, engine loop, forced answers and grading are those of the Settle study (stopping/settle_common.py and others), which is
not changed by any of this. Import this module FIRST: it tells them the model, the folders and the numbers of this study.
SHORT_ROOT and SHORT_CKPT move the folders; variables of the Settle study (SETTLE_ROOT, BASE_MODEL ...) are not listened to, so
that a shell in which that study was started cannot mix the two.
"""

import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if "stopping.settle_common" in sys.modules and not hasattr(sys.modules["stopping.settle_common"], "SHORT_CHAINS"):
    raise ImportError("import stopping.short_common before anything of the Settle study")
SMOKE = os.environ.get("SMOKE") == "1"
os.environ["BASE_MODEL"] = os.environ.get("SHORT_MODEL", "Qwen/Qwen3.5-4B")
os.environ["SETTLE_ROOT"] = os.environ.get("SHORT_ROOT", "runs/short_smoke" if SMOKE else "runs/short")
os.environ["SETTLE_CKPT"] = os.environ.get("SHORT_CKPT", "checkpoints/short_smoke" if SMOKE else "checkpoints/short")
os.environ["CAL"] = "runs/none"
os.environ.pop("ATTEMPT", None)
from evaluation import chat  # noqa: E402
from stopping import settle_common as c  # noqa: E402

REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a" if c.MODEL == "Qwen/Qwen3.5-4B" else None
PLAN = {
    "edges": (2000, 8192, 32768), "late": 8192,         # length bands by the base's thinking; "late": solved only after this many tokens
    "cap_test": 100_000, "caps_train": (8192, 16384), "share_inside": 0.4,
    "dev": {"math": 200, "choice": 100, "code": 60}, "train": {"math": 400, "choice": 250},
    "measure_samples": 4, "penalty_samples": 2, "penalty": 1.5, "loops": 0.10,
    "own": 8, "concise": 4, "pick": 4, "reliable": 7, "min_matched": 100,
    "updates": 150, "group": 8, "extra": 2, "kl": 1.0,
    "base_samples": 8, "samples": 4, "cap_samples": 4, "caps": (2048, 4096, 8192, 16384, 32768),
    "min_long": 30, "min_long_math": 15,
    "settle_questions": 125, "epochs": 3, "boundaries": 40, "code_boundaries": 12,      # arm F; the last three are the paper's
    "math500": 500, "read_tokens": 16, "program_tokens": 2048,      # asked for by the Settle study's functions
}
if SMOKE:
    PLAN.update({
        "edges": (400, 900, 1400), "late": 900, "cap_test": 2500, "caps_train": (1500, 2400), "dev": {"math": 12, "choice": 8, "code": 6},
        "train": {"math": 16, "choice": 8}, "own": 4, "concise": 2, "pick": 2, "reliable": 3, "min_matched": 2, "updates": 3, "group": 2, "extra": 1,
        "base_samples": 4, "samples": 2, "cap_samples": 2, "caps": (300, 600, 1200), "min_long": 2, "min_long_math": 1, "math500": 16,
        "settle_questions": 3, "epochs": 1,
    })
BANDS = ("<2k", "2-8k", "8-32k", "32-100k")
LONG = BANDS[2:]
ARMS = ("A", "B", "C", "C2", "D", "E", "F")       # F: stopping/short_settle.py, the others stopping/short_train.py
LINEAR = ["in_proj_qkv", "out_proj"]            # of the linear attention in 24 of the 32 layers: what q, k, v and o_proj are in the other 8
ROOT, CKPT = c.ROOT, c.CKPT
SETTINGS = ROOT / "settings.json"


def band_of(thinking):
    return BANDS[sum(thinking >= edge for edge in PLAN["edges"])]


def ends(tokenizer):
    """The tokens that end a reply. Written out because the model's configuration names only <|endoftext|>."""
    return [tokenizer.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")]


def sampling(name, tokenizer):
    """plain: as in every earlier long run. penalty: with the presence penalty of the model card. chosen: what the measurement decided."""
    if name == "chosen":
        name = settings()["sampling"]
    return {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "stop_token_ids": ends(tokenizer),
            **({"presence_penalty": PLAN["penalty"]} if name == "penalty" else {})}


def settings():
    if not SETTINGS.exists():
        raise SystemExit(f"{SETTINGS} is missing: the stage \"measure\" writes it")
    return json.loads(SETTINGS.read_text())


def seqs_for(cap):
    """Replies at once. Only 8 of the 32 layers keep keys and values: 32 kB a token, so about 3.2 M tokens fit on an H200. The mean
    reply is far below the cap; when too many get long at once, vLLM puts some aside and goes on with them later."""
    return 160 if cap > 32768 else 256


class Stream(c.Stream):
    """The same loop. Without prefix caching, which vLLM 0.34 calls experimental for models with linear attention."""

    def __init__(self, longest, max_seqs, model=None, revision=None, memory=0.90):
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        from vllm import LLM
        model, revision = (str(model), revision) if model else (c.MODEL, REVISION)
        self.max_seqs = max_seqs
        self.llm = LLM(model=model, revision=revision, tokenizer=c.MODEL, tokenizer_revision=REVISION or (None if Path(c.MODEL).exists() else "main"),
                       enable_prefix_caching=False, gpu_memory_utilization=memory, seed=0, max_model_len=longest + 64, max_num_seqs=max_seqs,
                       **chat.engine_options(model, revision))


c.SHORT_CHAINS, c.MODEL_REVISION, c.Stream, c.seqs_for = True, REVISION, Stream, seqs_for
c.PLAN.clear()
c.PLAN.update(PLAN)
