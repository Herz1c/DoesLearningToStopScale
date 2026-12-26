"""Per-token entropy of each rollout under a scorer model, teacher-forced on the rollout's own tokens.

    python entropy_viz/score.py --runs runs/entropy_4b --adapters checkpoints/4b_entropy \
        --pairs base:base grpo:grpo pilot_trace:pilot_trace base:grpo base:pilot_trace

For a pair "T:S" every rollout of model T is fed (prompt + all generated tokens) through model S once, and at
each generated position this keeps, from S's full next-token distribution at temperature 1 (no top-k/top-p):

    H     entropy, bits                       V     varentropy (variance of -log2 p), bits^2
    lp    log2 p of the token T actually wrote (its surprisal is -lp)
    rk    rank of that token in S's distribution (0 = S's own top choice), capped at 999
    ti/tp the 5 most likely tokens and their log2 p

Writes runs/entropy_4b/scores/T__S.jsonl, one row per rollout. Resumable per pair. Needs one GPU; the
adapters are LoRA folders under --adapters, applied with peft ("base" = adapters disabled).
"""

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation import chat  # noqa: E402
from stopping.readouts import read  # noqa: E402

MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen3-4B")
LN2 = math.log(2)
TOP = 5


def rounded(values, digits):
    return [round(float(v), digits) for v in values]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--adapters", type=Path, required=True)
    parser.add_argument("--pairs", nargs="+", required=True)
    parser.add_argument("--chunk", type=int, default=2048, help="Positions per vocabulary projection")
    arguments = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    adapters = sorted({p.split(":")[1] for p in arguments.pairs} - {"base"})
    if adapters:
        from peft import PeftModel
        for a in adapters:
            config = json.loads((arguments.adapters / a / "adapter_config.json").read_text())
            if "lm_head" in str(config.get("target_modules")) or config.get("modules_to_save"):
                raise SystemExit(f"{a}: adapts lm_head or saves modules; the manual projection below would miss it")
        model = PeftModel.from_pretrained(model, str(arguments.adapters / adapters[0]), adapter_name=adapters[0])
        for a in adapters[1:]:
            model.load_adapter(str(arguments.adapters / a), adapter_name=a)
        model.eval()
    causal = model.get_base_model() if adapters else model
    trunk, head = causal.model, causal.lm_head        # LoRA layers sit inside the trunk, toggled by peft

    out_dir = arguments.runs / "scores"
    out_dir.mkdir(parents=True, exist_ok=True)
    for pair in arguments.pairs:
        trace, scorer = pair.split(":")
        path = out_dir / f"{trace}__{scorer}.jsonl"
        done = {(r["question_id"], r["sample"]) for r in read(out_dir, path.name)} if path.exists() else set()
        todo = [r for r in read(arguments.runs / trace, "rollouts*.jsonl") if (r["question_id"], r["sample"]) not in done]
        print(f"{path}: {len(done)} done, {len(todo)} to go", flush=True)
        if not todo:
            continue
        if scorer != "base":
            model.set_adapter(scorer)
        started = time.monotonic()
        with path.open("a", encoding="utf-8") as stream:
            for k, r in enumerate(todo):
                prompt = chat.prompt_ids(tokenizer, r["prompt"])
                ids = torch.tensor([prompt + r["token_ids"]], device="cuda")
                with torch.inference_mode():
                    if scorer == "base" and adapters:
                        with model.disable_adapter():
                            hidden = trunk(input_ids=ids).last_hidden_state[0]
                    else:
                        hidden = trunk(input_ids=ids).last_hidden_state[0]
                    rows = {key: [] for key in ("H", "V", "lp", "rk", "ti", "tp")}
                    first, last = len(prompt) - 1, ids.shape[1] - 1       # positions that predict generated tokens
                    for s in range(first, last, arguments.chunk):
                        e = min(s + arguments.chunk, last)
                        logits = head(hidden[s:e]).float()
                        logp = torch.log_softmax(logits, -1)
                        p = logp.exp()
                        entropy = -(p * logp).sum(-1)
                        varentropy = (p * logp * logp).sum(-1) - entropy ** 2
                        target = ids[0, s + 1:e + 1].unsqueeze(-1)
                        chosen = logp.gather(-1, target).squeeze(-1)
                        rank = (logits > logits.gather(-1, target)).sum(-1).clamp(max=999)
                        top_lp, top_id = logp.topk(TOP, -1)
                        rows["H"] += rounded(entropy / LN2, 3)
                        rows["V"] += rounded(varentropy / LN2 ** 2, 3)
                        rows["lp"] += rounded(chosen / LN2, 3)
                        rows["rk"] += rank.tolist()
                        rows["ti"] += top_id.tolist()
                        rows["tp"] += [rounded(v, 2) for v in (top_lp / LN2).tolist()]
                    del hidden
                stream.write(json.dumps({"question_id": r["question_id"], "sample": r["sample"], **rows}) + "\n")
                stream.flush()
                if k % 20 == 19 or k == len(todo) - 1:
                    print(f"{trace}:{scorer} {k + 1}/{len(todo)} rollouts, {(time.monotonic() - started) / 60:.1f} min",
                          flush=True)


if __name__ == "__main__":
    main()
