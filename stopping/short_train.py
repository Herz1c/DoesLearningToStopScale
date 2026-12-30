"""Training of one arm. GPU.

    python stopping/short_train.py --arm B --out checkpoints/short/B --seed 0
    python stopping/short_train.py --check --out checkpoints/short/check       # speed and memory at full length; the result is only for short_check.py

An update is 8 target questions: the mean over them of the cross-entropy a token of the target reply (its thinking and its answer). C, C2 and
D add the mean over the update's "keep" replies of KL(base || model) a token; those are ordinary replies of the base. Means over tokens
first, over questions then: a short reply weighs as much as a long one. Arms with the same question list meet the same questions in the same order.

LoRA r 16, alpha 32 on the attention and MLP projections (those of the linear attention too), as in every earlier study of this project; AdamW 1e-4, warm-up over 5% of the
updates, cosine to zero, clip 1.0. State saved every 25 updates with the optimizer's; a restart goes on from there. One sequence a pass, never
packed: packing is broken for linear attention.
"""

import argparse
import json
import math
from pathlib import Path
import random
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stopping import short_common as s  # noqa: E402
from evaluation import chat  # noqa: E402
from stopping import settle_common as c, settle_train as base_train  # noqa: E402
from stopping.train_long import LOSS_CHUNK, TARGETS, head_backward, hidden_states, trace_loss  # noqa: E402

RANK, ALPHA, LR, CLIP = 16, 32, 1e-4, 1.0
SAVE_EVERY = 1 if c.SMOKE else 25
SOURCE = {"A": "A", "B": "B", "C": "B", "C2": "B", "D": "B", "E": "E"}       # whose target the arm learns
KEEPS = {"C": False, "C2": True, "D": True}                                 # with KL; True: also on questions without a reliable answer
base_train.RANK, base_train.ALPHA, base_train.TARGETS = RANK, ALPHA, TARGETS + s.LINEAR


def turns(ids, rng):
    """Every question once before any comes twice, for ever."""
    ids = sorted(ids)
    while ids:
        order = list(ids)
        rng.shuffle(order)
        yield from order


def schedule(rows, arm, seed):
    """[{"target": ids, "keep": ids}], one entry an update."""
    pool = [r["id"] for r in rows if r["reliable" if arm == "D" else "matched"]]
    others = [r["id"] for r in rows if not r["reliable"]]
    targets, extra = turns(pool, random.Random(f"{seed}:targets")), turns(others, random.Random(f"{seed}:others"))
    plan = []
    for _ in range(s.PLAN["updates"]):
        chosen = [next(targets) for _ in range(s.PLAN["group"])]
        keep = list(chosen) if arm in KEEPS else []
        if KEEPS.get(arm) and others:
            keep += [next(extra) for _ in range(s.PLAN["extra"])]
        plan.append({"target": chosen, "keep": keep})
    return plan


def sequences(rows, arm, tokenizer):
    """(id, "target" or "keep") -> (token ids, prompt length)."""
    end, found = tokenizer.convert_tokens_to_ids("<|im_end|>"), {}
    for r in rows:
        prompt = chat.prompt_ids(tokenizer, r["prompt"])
        if r["matched"]:
            reply = list(r["target"][SOURCE[arm]])
            found[r["id"], "target"] = (prompt + reply + ([] if reply[-1] == end else [end]), len(prompt))
        if arm in KEEPS:
            found[r["id"], "keep"] = (prompt + list(r["keep"]), len(prompt))
    return found


def keep_loss(model, ids, prompt_length, scale):
    """Mean KL(base || model) over the reply; the base is the same weights with the adapter off."""
    with torch.no_grad(), model.disable_adapter():
        base, reference = hidden_states(model, ids)
        reference = reference[prompt_length - 1:-1].detach()
    base, hidden = hidden_states(model, ids)
    states = hidden[prompt_length - 1:-1]

    def part(logits, start):
        with torch.no_grad():
            log_q = F.log_softmax(base.lm_head(reference[start:start + LOSS_CHUNK]).float(), dim=-1)
        return (log_q.exp() * (log_q - F.log_softmax(logits, dim=-1))).sum() / states.shape[0]
    return head_backward(base, states, part, scale)


def rate(step, steps):
    return LR * min(1.0, (step + 1) / max(1, steps // 20)) * 0.5 * (1 + math.cos(math.pi * step / max(1, steps)))


def identity(plan, found, arm, seed):
    return c.fingerprint(plan, sorted([*k, *v] for k, v in found.items()), arm, seed, s.PLAN["kl"], c.MODEL, s.REVISION, c.program(__file__),
                         c.program(Path(__file__).with_name("train_long.py")))


def train(plan, found, out, seed, made_of, stop_after=None):
    torch.manual_seed(seed)
    model = base_train.new_model(c.MODEL, c.DEVICE)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=LR, weight_decay=0.0)
    first = base_train.restore(out, model, optimizer, c.DEVICE, made_of)
    print(f"{len(plan)} updates{f', continuing after {first}' if first else ''}, {sum(p.numel() for p in parameters) / 1e6:.1f} M trained weights", flush=True)
    model.train()
    started, tokens = time.monotonic(), 0
    for step in range(first, len(plan)):
        for g in optimizer.param_groups:
            g["lr"] = rate(step, len(plan))
        losses = {"target": 0.0, "keep": 0.0}
        for kind, weight in (("target", 1.0), ("keep", s.PLAN["kl"])):
            for question in plan[step][kind]:
                ids, prompt_length = found[question, kind]
                ids, share = torch.tensor([ids], device=c.DEVICE), 1 / len(plan[step][kind])
                loss = trace_loss(model, ids, prompt_length, share)[0] if kind == "target" else keep_loss(model, ids, prompt_length, weight * share)
                losses[kind] += loss * share
                tokens += ids.shape[1]
        if not all(map(math.isfinite, losses.values())):
            raise SystemExit(f"update {step + 1}: the loss is {losses}")
        torch.nn.utils.clip_grad_norm_(parameters, CLIP)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        seconds = time.monotonic() - started
        if step % 5 == 0 or step == len(plan) - 1:
            print(f"update {step + 1}/{len(plan)}  cross-entropy {losses['target']:.4f}  KL {losses['keep']:.5f}  {seconds / 60:.0f} min, "
                  f"~{seconds / 60 / (step + 1 - first) * (len(plan) - step - 1):.0f} left, {tokens / seconds:.0f} tokens/s", flush=True)
        if (step + 1) % SAVE_EVERY == 0 and step + 1 < len(plan) or stop_after == step + 1:
            base_train.save(out, model, optimizer, step + 1, made_of)
        if stop_after == step + 1:          # tests only
            break
    return model, tokens / max(1e-9, time.monotonic() - started)


def entropy(model, found, count=4):
    """Mean cross-entropy a token of the first targets, for comparing the adapter with the merged weights."""
    base, values = model.get_base_model() if hasattr(model, "get_base_model") else model, []
    with torch.no_grad():
        for key in [k for k in sorted(found) if k[1] == "target"][:count]:
            ids, prompt_length = found[key]
            ids = torch.tensor([ids[:prompt_length + 2048]], device=c.DEVICE)
            hidden = base.model(input_ids=ids, use_cache=False).last_hidden_state[0][prompt_length - 1:-1]
            values.append(F.cross_entropy(base.lm_head(hidden).float(), ids[0, prompt_length:]).item())
    return values


def finish(model, out, found, made_of, **more):
    model.eval()
    before = entropy(model, found)
    model.save_pretrained(out / "adapter")
    c.remove(out / "merged.tmp")
    merged = model.merge_and_unload()
    apart = [abs(a - b) for a, b in zip(before, entropy(merged, found))]
    print(f"merged against adapter, cross-entropy of {len(apart)} replies: at most {max(apart):.4f} apart", flush=True)
    if not all(x < 0.05 for x in apart):
        raise SystemExit("merging changed the model")
    merged.save_pretrained(out / "merged.tmp")
    c.tokenizer_of().save_pretrained(out / "merged.tmp")
    c.remove(out / "merged")
    (out / "merged.tmp").rename(out / "merged")
    (out / "done.json").write_text(json.dumps({"fingerprint": made_of, "base": [c.MODEL, s.REVISION], "rank": RANK, "alpha": ALPHA, "lr": LR, **more}, indent=1))
    c.remove(out / "state.pt")


def check(out):
    """Three updates with both losses at the longest training length."""
    length, rng = max(s.PLAN["caps_train"]), random.Random(0)
    group = [str(k) for k in range(s.PLAN["group"])]
    found = {(q, kind): ([rng.randrange(50_000) for _ in range(length)], 200) for q in group for kind in ("target", "keep")}
    plan = [{"target": group, "keep": group}] * 3
    c.remove(out)
    model, speed = train(plan, found, out, 0, "check")
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0
    finish(model, out, found, "check", tokens_per_second=round(speed), peak_gib=round(peak))
    print(f"MEASURED: {speed:.0f} tokens/s at {length} tokens, peak memory {peak:.0f} GiB")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", choices=tuple(SOURCE))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--check", action="store_true")
    a = parser.parse_args()
    if a.check:
        return check(a.out)
    rows = c.read_rows(s.ROOT / "bank" / "examples.jsonl")
    plan, found = schedule(rows, a.arm, a.seed), sequences(rows, a.arm, c.tokenizer_of())
    made_of = identity(plan, found, a.arm, a.seed)
    if (a.out / "done.json").exists():
        if json.loads((a.out / "done.json").read_text())["fingerprint"] != made_of:
            raise SystemExit(f"{a.out} was trained on something else. Move it away to train anew")
        return print("already trained")
    model, _ = train(plan, found, a.out, a.seed, made_of)
    finish(model, a.out, found, made_of, arm=a.arm, seed=a.seed)


if __name__ == "__main__":
    main()
