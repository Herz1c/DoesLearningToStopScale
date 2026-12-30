"""Do the engine and the trainer see the same model? GPU, two jobs.

    python stopping/short_check.py replies checkpoints/short/check/merged       # vLLM: a few replies with their log-probabilities
    python stopping/short_check.py compare checkpoints/short/check/merged       # Transformers: the same tokens again
    python stopping/short_check.py gradient checkpoints/short/check             # the fast kernels' gradients against plain PyTorch

For the base and for a merged checkpoint. They came apart for this family elsewhere (a KL of 0.95 with packed batches), and a merged
checkpoint is saved as a text-only model, which the engine loads through another class than the base.

"gradient": Transformers computes the linear attention with flash-linear-attention where that is installed. "compare" sees only what comes out of
it; the training also rests on what its backward pass gives. So the adapter's gradient on one chain of real text is worked out twice, with the
kernels and without. Rounding makes them differ a little; a wrong one points elsewhere.
"""

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stopping import short_common as s  # noqa: E402
from evaluation import chat  # noqa: E402
from stopping import settle_common as c  # noqa: E402

LIMIT = 0.10         # mean difference of a token's log-probability, in nats
ALIKE = 0.95         # least cosine between the two gradients, over all weights and for each kind of layer
KERNELS = ("fla", "causal_conv1d")
QUESTIONS = ["How many positive divisors does 5040 have?", "A train covers 180 km in 2 hours and 15 minutes. What is its mean speed?",
             "What is the remainder of 7^100 divided by 13?", "Name the smallest prime larger than 200 and explain why it is prime."]


def replies(model):
    tokenizer, rows = c.tokenizer_of(), []
    prompts = [chat.prompt_ids(tokenizer, [{"role": "user", "content": q}]) for q in QUESTIONS]
    engine = c.Stream(max(map(len, prompts)) + 1024, 8, model)

    def done(key, output):
        ids = list(output.token_ids)
        rows.append({"prompt": prompts[key], "ids": ids, "logprobs": [place[t].logprob for t, place in zip(ids, output.logprobs)]})
    engine.run([(k, p, {"temperature": 1.0, "max_tokens": 1024, "seed": k, "logprobs": 0, "stop_token_ids": s.ends(tokenizer)}) for k, p in enumerate(prompts)], done, "check", len(prompts))
    c.write_rows(place_of(model), rows)
    one_close(engine, prompts[0], chat.think_ids(tokenizer)[1])


def one_close(engine, prompt, close):
    """What arm F's replies rest on (short_generate.py --once): a request ends at </think> and says so, and a forbidden token does not come."""
    from stopping.short_generate import first_part
    found = {}
    engine.run([("stop", prompt, {"temperature": 1.0, "max_tokens": 8, "seed": 0, "stop_token_ids": [close], "logit_bias": {close: 100.0}}),
                ("free", prompt, {"temperature": 0.0, "max_tokens": 8})], found.__setitem__, "one close", 2)
    usual = list(found["free"].token_ids)[0]
    engine.run([("banned", prompt, {"temperature": 0.0, "max_tokens": 8, "logit_bias": {usual: -100.0}})], found.__setitem__, "one close", 1)
    if first_part(found["stop"], close) != ([close], True) or usual in found["banned"].token_ids:
        raise SystemExit(f"the engine does not stop at </think> or does not forbid a token: {first_part(found['stop'], close)}, {usual}, {list(found['banned'].token_ids)}")
    print("one </think>: the engine stops at it and can forbid it", flush=True)


def place_of(model):
    return s.ROOT / "check" / f"{'merged' if model else 'base'}.jsonl"


def compare(model):
    import torch
    from transformers import AutoModelForCausalLM
    loaded = AutoModelForCausalLM.from_pretrained(model or c.MODEL, revision=None if model else s.REVISION, dtype=torch.bfloat16).to(c.DEVICE).eval()
    apart = []
    for r in c.read_rows(place_of(model)):
        ids = torch.tensor([r["prompt"] + r["ids"]], device=c.DEVICE)
        with torch.no_grad():
            hidden = loaded.model(input_ids=ids, use_cache=False).last_hidden_state[0][len(r["prompt"]) - 1:-1]
            values = torch.log_softmax(loaded.lm_head(hidden).float(), -1).gather(1, ids[0, len(r["prompt"]):, None])[:, 0].tolist()
        apart += [abs(a - b) for a, b in zip(values, r["logprobs"])]
    mean = sum(apart) / len(apart)
    print(f"{'merged' if model else 'base'}: {len(apart)} tokens, log-probabilities {mean:.4f} apart on average, at most {max(apart):.2f}", flush=True)
    return mean


def one_gradient(how, adapter, out):
    """The adapter's gradient on the check's replies, joined to one chain. how: "fast" as in training, "plain" without the kernels."""
    if how == "plain":
        sys.modules.update({name: None for name in KERNELS})        # before the first import of Transformers' model
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    from stopping.train_long import trace_loss
    base = AutoModelForCausalLM.from_pretrained(c.MODEL, revision=s.REVISION, dtype=torch.bfloat16).to(c.DEVICE)
    used = [name for name in KERNELS if sys.modules.get(name)]         # those the model's code really could load
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    model = PeftModel.from_pretrained(base, adapter, is_trainable=True).train()
    rows = c.read_rows(place_of(None))
    ids = torch.tensor([[t for r in rows for t in r["prompt"] + r["ids"]]], device=c.DEVICE)
    loss = trace_loss(model, ids, len(rows[0]["prompt"]), 1.0)[0]
    torch.save({"loss": loss, "tokens": ids.shape[1], "used": used, "gradient": {n: p.grad.float().cpu() for n, p in model.named_parameters() if p.grad is not None}}, out)


def alike(fast, plain):
    """kind of layer -> cosine between the two gradients; "all": over every weight."""
    import torch
    if fast.keys() != plain.keys() or not fast:
        raise SystemExit("the two passes did not train the same weights")
    sums = {}
    for name in fast:
        for kind in ("all", name.split(".lora_")[0].split(".")[-1]):
            a, b = fast[name].double().flatten(), plain[name].double().flatten()
            sums[kind] = sums.get(kind, torch.zeros(3, dtype=torch.double)) + torch.stack([a @ b, a @ a, b @ b])
    return {kind: float(ab / (aa * bb).sqrt()) for kind, (ab, aa, bb) in sums.items()}


def gradient(folder):
    import subprocess
    import torch
    files = {how: s.ROOT / "check" / f"gradient.{how}.pt" for how in ("fast", "plain")}
    for how, path in files.items():
        subprocess.run([sys.executable, __file__, f"one_{how}", str(Path(folder) / "adapter")], check=True)
    fast, plain = (torch.load(path, map_location="cpu", weights_only=True) for path in files.values())
    found = alike(fast["gradient"], plain["gradient"])
    (s.ROOT / "check.gradient.json").write_text(json.dumps({"kernels": fast["used"], "tokens": fast["tokens"], "loss": [fast["loss"], plain["loss"]], "cosine": found}, indent=1))
    print(f"kernels {fast['used'] or 'none: plain PyTorch, right but slow'}; one chain of {fast['tokens']} tokens; loss {fast['loss']:.4f} and {plain['loss']:.4f}; cosine of the gradients: "
          + ", ".join(f"{k} {v:.4f}" for k, v in sorted(found.items())), flush=True)
    for path in files.values():
        path.unlink()
    if not all(v >= ALIKE for v in found.values()) or not abs(fast["loss"] - plain["loss"]) < 0.05:
        raise SystemExit(f"the fast kernels do not give the gradients of the plain version (cosine below {ALIKE}): the arms would be trained wrongly")


def main():
    what, merged = sys.argv[1:]
    if what == "gradient":
        return gradient(merged)
    if what in ("one_fast", "one_plain"):
        return one_gradient(what[4:], merged, s.ROOT / "check" / f"gradient.{what[4:]}.pt")
    if what == "replies":
        import subprocess
        for model in ("", merged):          # one engine a process: a second one in the same process does not get its memory back
            subprocess.run([sys.executable, __file__, "one", model], check=True)
    elif what == "one":
        replies(merged or None)
        chat.leave()
    else:
        means = [compare(None), compare(merged)]
        (s.ROOT / "check.json").write_text(json.dumps(dict(zip(("base", "merged"), means))))
        if max(means) > LIMIT and c.DEVICE != "cpu":
            raise SystemExit(f"the engine and the trainer disagree by more than {LIMIT} nats a token: nothing that is trained here would be what is measured")


if __name__ == "__main__":
    main()
