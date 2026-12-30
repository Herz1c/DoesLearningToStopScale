"""Settle's training (arXiv 2609.38997, equation 2 and appendix D), as registered: nothing here is tuned.

    python stopping/settle_train.py --replies runs/settle/train/replies.jsonl --labels runs/settle/train/labels.jsonl \
        --data runs/settle/lists/train.jsonl --samples 2 --out checkpoints/settle/s0 --seed 0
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

Both the saved state and done.json carry a fingerprint of the chains, labels, seed, settings, base model and this file. A
restart with anything else stops with an error: it would be neither the old run nor a new one. Training also refuses to
start unless every question has all its chains and labels.

--stop-weight 0.025 trains the study's side arm: the weight Settle's authors chose on harder problems (their table 24).
"""

import argparse
import json
import math
import os
from pathlib import Path
import random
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
LR, CLIP, GROUP, UPDATES = 3e-4, 1.0, 8, 375
SAVE_EVERY = 1 if c.SMOKE else 25


def examples(data, replies, labels, tokenizer, limit, samples):
    """[{ids, prompt_length, cuts, y}]; a boundary is kept while the position it is trained at is inside the limit. Every
    question needs its chains 0 ... samples - 1, all labelled: anything less would be another training than the registered."""
    questions = {r["id"]: r for r in c.read_rows(data)}
    chains, marks = c.keyed(c.read_rows(replies), replies), c.keyed(c.read_rows(labels), labels)
    needed = {(q, s) for q in questions for s in range(samples)}
    if set(marks) != needed or not needed <= set(chains):
        raise SystemExit(f"{len(questions)} questions x {samples} chains are needed; {len(needed - set(chains))} chains and {len(needed - set(marks))} "
                         f"labels are missing, {len(set(marks) - needed)} labels belong to no such chain")
    end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    rows = []
    for key in sorted(needed):
        r, reply = marks[key], chains[key]
        if len(r["cuts"]) != len(r["y"]) or set(r["y"]) - {0, 1} or r["cuts"] != sorted(set(r["cuts"])) or r["end"] != c.thinking_end(reply):
            raise SystemExit(f"the labels of {key} do not fit their chain")
        prompt, completion = chat.prompt_ids(tokenizer, questions[r["id"]]["prompt"]), list(reply["token_ids"])
        if reply["finished"] and completion[-1] != end:
            completion.append(end)
        completion = completion[:limit - len(prompt)]
        inside = [(cut, y) for cut, y in zip(r["cuts"], r["y"]) if cut < len(completion)]
        rows.append({"ids": prompt + completion, "prompt_length": len(prompt), "key": [r["id"], r["sample"]],
                     "cuts": [cut for cut, _ in inside], "y": [y for _, y in inside]})
    return rows


def identity(rows, seed, epochs, stop_weight):
    """Fingerprint of everything that decides what the training makes."""
    return c.fingerprint([[r["key"], r["ids"], r["prompt_length"], r["cuts"], r["y"]] for r in rows], seed, epochs, stop_weight,
                         c.MODEL, c.MODEL_REVISION, c.program(__file__), c.program(Path(__file__).with_name("train_long.py")))


def log_not(logits, token):
    """log(1 - p(token)) as the share of all other tokens. From log p itself it would be lost where p rounds to 1 - with no
    gradient left exactly where "go on" has to push hardest."""
    others = logits.clone()
    others[:, token] = float("-inf")
    return torch.logsumexp(others, -1) - torch.logsumexp(logits, -1)


def settle_loss(model, ids, prompt_length, cuts, y, close_id, scale, stop_weight=STOP_WEIGHT):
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
    seen = torch.zeros(3, device=states.device)         # KL, p at stop, p at go on: read once per chain, not once per chunk

    def part(logits, start):
        k = kind[start:start + LOSS_CHUNK]
        log_p = F.log_softmax(logits, dim=-1)
        with torch.no_grad():
            log_q = F.log_softmax(base.lm_head(reference[start:start + LOSS_CHUNK]).float(), dim=-1)
        other = k == -1
        kl = (log_q[other].exp() * (log_q[other] - log_p[other])).sum()
        close = log_p[:, close_id]
        with torch.no_grad():
            seen.add_(torch.stack([kl, close[k == 1].exp().sum(), close[k == 0].exp().sum()]))
        return KL_WEIGHT * kl - stop_weight * close[k == 1].sum() - log_not(logits[k == 0], close_id).sum()
    loss = head_backward(base, states, part, scale)
    kl, stop, go = seen.tolist()
    return loss, {"kl": kl, "others": int((kind == -1).sum()), "p_stop": stop, "stops": sum(y), "p_go": go, "goes": len(y) - sum(y)}


def rate(step, steps):
    return LR * min(1.0, (step + 1) / max(1, steps // 10)) * max(0.0, 1 - step / max(steps, 1))


def new_model(name, device):
    """The frozen base with a fresh adapter on it."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(name, revision=c.MODEL_REVISION, dtype=torch.bfloat16).to(device)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    return get_peft_model(model, LoraConfig(r=RANK, lora_alpha=ALPHA, lora_dropout=0.0, target_modules=TARGETS,
                                            task_type="CAUSAL_LM"))


def save(out, model, optimizer, step, made_of):
    """Everything a restart needs, in one file that is either the old or the new one."""
    out.mkdir(parents=True, exist_ok=True)
    weights = {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}
    torch.save({"step": step, "made_of": made_of, "weights": weights, "optimizer": optimizer.state_dict()}, out / "state.tmp")
    os.replace(out / "state.tmp", out / "state.pt")


def restore(out, model, optimizer, device, made_of):
    if not (out / "state.pt").exists():
        return 0
    state = torch.load(out / "state.pt", map_location=device, weights_only=True)
    if state["made_of"] != made_of:
        raise SystemExit(f"{out}/state.pt comes from other chains, labels, settings or another version of this file. Move the folder away to start anew")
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


def train(rows, out, seed, epochs, close_id, model_name=c.MODEL, device=c.DEVICE, stop_after=None, stop_weight=STOP_WEIGHT):
    torch.manual_seed(seed)         # the adapter's random start
    model = new_model(model_name, device)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=LR, weight_decay=0.0)
    order = order_of(len(rows), epochs, seed)
    steps = math.ceil(len(order) / GROUP)
    made_of = identity(rows, seed, epochs, stop_weight)
    first = restore(out, model, optimizer, device, made_of)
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
            loss, detail = settle_loss(model, ids, row["prompt_length"], row["cuts"], row["y"], close_id, 1 / len(group), stop_weight)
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
            save(out, model, optimizer, step + 1, made_of)
        if stop_after == step + 1:          # tests only
            save(out, model, optimizer, step + 1, made_of)
            return model
    return model


def boundary_scores(model, rows, close_id, count=4):
    """log p(</think>) at the boundaries of the first chains that have some."""
    from stopping.settle_score import scores
    base, values = model.get_base_model() if hasattr(model, "get_base_model") else model, []
    for r in [r for r in rows if r["cuts"]][:count]:
        ids = torch.tensor([r["ids"]], device=next(base.parameters()).device)
        values += scores(base, ids, [r["prompt_length"] + cut for cut in r["cuts"]], close_id)
    return torch.tensor(values)


def check_merge(before, model, rows, close_id):
    """The merged weights are rounded to bfloat16, so they are not exactly the adapter; they must decide the same."""
    after = boundary_scores(model, rows, close_id)
    # below a probability of e-12 the card's rounding is larger than the values are worth
    apart = (after.clamp(min=-12) - before.clamp(min=-12)).abs()
    print(f"merged against adapter, log p(</think>) at {len(apart)} boundaries: {apart.mean():.3f} apart on average, at most {apart.max():.3f}", flush=True)
    if not torch.isfinite(apart).all() or apart.mean() > 0.5:
        raise SystemExit("merging changed the model: the merged weights do not score </think> as the trained adapter did")


def finish(model, out, seed, rows, tokenizer, stop_weight=STOP_WEIGHT):
    model.eval()
    close_id = chat.think_ids(tokenizer)[1]
    before = boundary_scores(model, rows, close_id)
    model.save_pretrained(out / "adapter", safe_serialization=True)
    temporary = out / "merged.tmp"
    c.remove(temporary)
    merged = model.merge_and_unload()
    check_merge(before, merged, rows, close_id)
    merged.save_pretrained(temporary, safe_serialization=True)
    tokenizer.save_pretrained(temporary)
    c.remove(out / "merged")
    os.replace(temporary, out / "merged")
    (out / "done.json").write_text(json.dumps({"fingerprint": identity(rows, seed, c.PLAN["epochs"], stop_weight), "base": [c.MODEL, c.MODEL_REVISION], "seed": seed, "chains": len(rows), "stop_weight": stop_weight,
                                               "kl_weight": KL_WEIGHT, "rank": RANK, "alpha": ALPHA, "lr": LR}, indent=1))
    c.remove(out / "state.pt")


def measure(length, tokenizer, close_id):
    """Three updates on random chains of full length: what the real run needs at worst."""
    vocabulary, rng = 50_000, random.Random(0)
    cuts = list(range(100, length - 300, 200))[:40]
    rows = [{"ids": [rng.randrange(vocabulary) for _ in range(length)], "prompt_length": 200, "key": [str(k), 0],
             "cuts": cuts, "y": [n % 2 for n in range(len(cuts))]} for k in range(GROUP * 3)]
    c.remove(c.ROOT / "measure")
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
    parser.add_argument("--samples", type=int, help="Chains per question")
    parser.add_argument("--stop-weight", type=float, default=STOP_WEIGHT)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--measure", type=int)
    a = parser.parse_args()
    tokenizer = c.tokenizer_of()
    close_id = chat.think_ids(tokenizer)[1]
    if a.measure:
        return measure(a.measure, tokenizer, close_id)
    rows = examples(a.data, a.replies, a.labels, tokenizer, c.PLAN["cap_train"], a.samples)
    if not c.SMOKE and math.ceil(len(rows) * c.PLAN["epochs"] / GROUP) != UPDATES:
        raise SystemExit(f"{len(rows)} chains do not make the registered {UPDATES} updates")
    if (a.out / "done.json").exists():
        if json.loads((a.out / "done.json").read_text())["fingerprint"] != identity(rows, a.seed, c.PLAN["epochs"], a.stop_weight):
            raise SystemExit(f"{a.out} was trained on other chains, labels, settings or by another version of this file. Move it away to train anew")
        return print(f"{a.out}: already trained")
    model = train(rows, a.out, a.seed, c.PLAN["epochs"], close_id, stop_weight=a.stop_weight)
    finish(model, a.out, a.seed, rows, tokenizer, a.stop_weight)
    print(f"saved {a.out}/merged")


if __name__ == "__main__":
    main()
