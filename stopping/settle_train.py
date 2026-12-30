"""Settle's training (arXiv 2609.38997, equation 2 and appendix D), as registered: nothing here is tuned.

    python stopping/settle_train.py --replies runs/settle/train/replies.jsonl --labels runs/settle/train/labels.jsonl \
        --data runs/settle/lists/train.jsonl --out checkpoints/settle/s0 --seed 0
    python stopping/settle_train.py --measure 8192          # speed and memory at full length, nothing kept

Per chain:   - sum over boundaries of [ 0.10 * y * log p(</think>) + (1 - y) * log(1 - p(</think>)) ]
             + 0.20 * sum over every other reply position of KL(base || model)

Both are sums, not means (stopping/train_long.py: decision_loss takes means - one reason its result says little about
Settle). The base is the same weights with the adapter off. The chain's own end is not a boundary; it stays among the
"other" positions. Chains are cut at 8,192 tokens, prompt included.

LoRA r 32, alpha 64, no dropout, attention projections; AdamW 3e-4, no weight decay, clip 1.0; one chain per pass, the
gradient averaged over 8; 3 epochs (375 updates for 1,000 chains); learning rate rises over the first tenth of the
updates and falls linearly over all of them. bfloat16, activation checkpointing.

Saved every 25 updates with the optimizer's state: a run stopped and started again ends with the same adapter as one
that was not stopped (up to the arithmetic of the card). At the end the adapter is merged into the weights
(<out>/merged), as in the paper; the engine then runs it at the base model's speed. <out>/done.json comes last.
"""

import argparse
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation import chat  # noqa: E402
from stopping import settle_common as c  # noqa: E402
from stopping.train_long import LOSS_CHUNK, head_backward, hidden_states  # noqa: E402

STOP_WEIGHT, KL_WEIGHT = 0.10, 0.20
RANK, ALPHA, TARGETS = 32, 64, ["q_proj", "k_proj", "v_proj", "o_proj"]
LR, CLIP, GROUP = 3e-4, 1.0, 8
SAVE_EVERY = 1 if c.SMOKE else 25


def examples(data, replies, labels, tokenizer, limit):
    """[{ids, prompt_length, cuts, y}]; a boundary is kept while the position it is trained at is inside the limit."""
    questions = {r["id"]: r for r in c.read_rows(data)}
    chains = c.keyed(c.read_rows(replies), replies)
    end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    rows = []
    for r in sorted(c.read_rows(labels), key=lambda r: (r["id"], r["sample"])):
        if r["id"] not in questions:
            continue
        reply = chains[(r["id"], r["sample"])]
        prompt, completion = chat.prompt_ids(tokenizer, questions[r["id"]]["prompt"]), list(reply["token_ids"])
        if reply["finished"] and completion[-1] != end:
            completion.append(end)
        completion = completion[:limit - len(prompt)]
        inside = [(cut, y) for cut, y in zip(r["cuts"], r["y"]) if cut < len(completion)]
        rows.append({"ids": prompt + completion, "prompt_length": len(prompt), "key": [r["id"], r["sample"]],
                     "cuts": [cut for cut, _ in inside], "y": [y for _, y in inside]})
    return rows


def log_not(log_p):
    """log(1 - p) from log p, finite even when the model is sure."""
    return torch.log(-torch.expm1(log_p.clamp(max=-1e-6)))


def settle_loss(model, ids, prompt_length, cuts, y, close_id, scale):
    """The loss above for one chain, and its gradient times `scale`. Reply position j is predicted by hidden state
    prompt_length - 1 + j, so the decision at a boundary after `cut` tokens is row `cut`."""
    with torch.no_grad(), model.disable_adapter():
        base, reference = hidden_states(model, ids)
        reference = reference[prompt_length - 1:-1].detach()
    base, hidden = hidden_states(model, ids)
    states = hidden[prompt_length - 1:-1]
    kind = torch.full((states.shape[0],), -1, dtype=torch.long, device=states.device)       # -1 other, 0 go on, 1 stop
    if cuts:
        kind[torch.tensor(cuts, device=states.device)] = torch.tensor(y, device=states.device)
    seen = {"kl": 0.0, "stop": 0.0, "go": 0.0}

    def part(logits, start):
        k = kind[start:start + LOSS_CHUNK]
        log_p = F.log_softmax(logits, dim=-1)
        with torch.no_grad():
            log_q = F.log_softmax(base.lm_head(reference[start:start + LOSS_CHUNK]).float(), dim=-1)
        other = k == -1
        kl = (log_q[other].exp() * (log_q[other] - log_p[other])).sum()
        close = log_p[:, close_id]
        seen["kl"] += kl.item()
        seen["stop"] += close[k == 1].exp().sum().item()
        seen["go"] += close[k == 0].exp().sum().item()
        return KL_WEIGHT * kl - STOP_WEIGHT * close[k == 1].sum() - log_not(close[k == 0]).sum()
    loss = head_backward(base, states, part, scale)
    return loss, {"kl": seen["kl"], "others": int((kind == -1).sum()), "p_stop": seen["stop"], "stops": int((kind == 1).sum()),
                  "p_go": seen["go"], "goes": int((kind == 0).sum())}


def rate(step, steps):
    return LR * min(1.0, (step + 1) / max(1, steps // 10)) * max(0.0, 1 - step / max(steps, 1))


def new_model(name, device):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(device)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    return get_peft_model(model, LoraConfig(r=RANK, lora_alpha=ALPHA, lora_dropout=0.0, target_modules=TARGETS,
                                            task_type="CAUSAL_LM"))


def save(out, model, optimizer, step):
    """Everything a restart needs, in one file that is either the old or the new one."""
    out.mkdir(parents=True, exist_ok=True)
    weights = {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}
    torch.save({"step": step, "weights": weights, "optimizer": optimizer.state_dict()}, out / "state.tmp")
    os.replace(out / "state.tmp", out / "state.pt")


def restore(out, model, optimizer, device):
    if not (out / "state.pt").exists():
        return 0
    state = torch.load(out / "state.pt", map_location=device, weights_only=True)
    own = {n: p for n, p in model.named_parameters() if p.requires_grad}
    assert own.keys() == state["weights"].keys(), "the saved adapter has other weights"
    with torch.no_grad():
        for name, value in state["weights"].items():
            own[name].copy_(value)
    optimizer.load_state_dict(state["optimizer"])
    return state["step"]


def order_of(count, epochs, seed):
    rng, order = random.Random(seed), []
    for _ in range(epochs):
        epoch = list(range(count))
        rng.shuffle(epoch)
        order += epoch
    return order


def train(rows, out, seed, epochs, close_id, model_name=c.MODEL, device=c.DEVICE, stop_after=None):
    torch.manual_seed(seed)         # the adapter's random start
    model = new_model(model_name, device)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=LR, weight_decay=0.0)
    order = order_of(len(rows), epochs, seed)
    steps = math.ceil(len(order) / GROUP)
    first = restore(out, model, optimizer, device)
    print(f"{len(rows)} chains, {sum(len(r['cuts']) for r in rows)} boundaries, {sum(map(lambda r: sum(r['y']), rows))} of them stop; "
          f"{steps} updates{f', continuing after {first}' if first else ''}", flush=True)
    model.train()
    started, tokens = time.monotonic(), 0
    for step in range(first, steps):
        group = order[step * GROUP:(step + 1) * GROUP]
        for g in optimizer.param_groups:
            g["lr"] = rate(step, steps)
        total, seen = 0.0, {}
        for index in group:
            row = rows[index]
            ids = torch.tensor([row["ids"]], device=device)
            loss, detail = settle_loss(model, ids, row["prompt_length"], row["cuts"], row["y"], close_id, 1 / len(group))
            total += loss / len(group)
            tokens += ids.shape[1]
            for key, value in detail.items():
                seen[key] = seen.get(key, 0) + value
        if not math.isfinite(total):
            raise SystemExit(f"update {step + 1}: the loss is {total}")
        torch.nn.utils.clip_grad_norm_(parameters, CLIP)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        seconds = time.monotonic() - started
        if step % 5 == 0 or step == steps - 1:
            print(f"update {step + 1}/{steps}  loss {total:.3f}  p(</think>) at stop {seen['p_stop'] / max(1, seen['stops']):.3f}, "
                  f"at go on {seen['p_go'] / max(1, seen['goes']):.4f}  KL per token {seen['kl'] / max(1, seen['others']):.5f}  "
                  f"{seconds / 60:.0f} min, ~{seconds / 60 / (step + 1 - first) * (steps - step - 1):.0f} left, "
                  f"{tokens / seconds:.0f} tokens/s", flush=True)
        if (step + 1) % SAVE_EVERY == 0 and step + 1 < steps:
            save(out, model, optimizer, step + 1)
        if stop_after == step + 1:          # tests only
            save(out, model, optimizer, step + 1)
            return model
    return model


def finish(model, out, seed, rows, tokenizer):
    model.save_pretrained(out / "adapter", safe_serialization=True)
    temporary = out / "merged.tmp"
    shutil.rmtree(temporary, ignore_errors=True)
    model.merge_and_unload().save_pretrained(temporary, safe_serialization=True)
    tokenizer.save_pretrained(temporary)
    shutil.rmtree(out / "merged", ignore_errors=True)
    os.replace(temporary, out / "merged")
    (out / "done.json").write_text(json.dumps({"base": c.MODEL, "seed": seed, "chains": len(rows), "stop_weight": STOP_WEIGHT,
                                               "kl_weight": KL_WEIGHT, "rank": RANK, "alpha": ALPHA, "lr": LR}, indent=1))
    (out / "state.pt").unlink(missing_ok=True)


def measure(length, tokenizer, close_id):
    """Three updates on random chains of full length: what the real run needs at worst."""
    vocabulary, rng = 50_000, random.Random(0)
    cuts = list(range(100, length - 300, 200))[:40]
    rows = [{"ids": [rng.randrange(vocabulary) for _ in range(length)], "prompt_length": 200, "key": [str(k), 0],
             "cuts": cuts, "y": [n % 2 for n in range(len(cuts))]} for k in range(GROUP * 3)]
    started = time.monotonic()
    train(rows, c.ROOT / "measure", 0, 1, close_id)
    seconds = time.monotonic() - started
    print(f"MEASURED training at {length} tokens: {len(rows) * length / seconds:.0f} tokens/s with loading, peak memory "
          f"{torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0:.0f} GiB")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--replies", type=Path)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--measure", type=int)
    a = parser.parse_args()
    tokenizer = c.tokenizer_of()
    close_id = chat.think_ids(tokenizer)[1]
    if a.measure:
        return measure(a.measure, tokenizer, close_id)
    if (a.out / "done.json").exists():
        return print(f"{a.out}: already trained")
    rows = examples(a.data, a.replies, a.labels, tokenizer, c.PLAN["cap_train"])
    model = train(rows, a.out, a.seed, c.PLAN["epochs"], close_id)
    finish(model, a.out, a.seed, rows, tokenizer)
    print(f"saved {a.out}/merged")


if __name__ == "__main__":
    main()
