"""Do the engine and the trainer see the same model? GPU, two jobs.

    python stopping/short_check.py replies checkpoints/short/check/merged       # vLLM: a few replies with their log-probabilities
    python stopping/short_check.py compare checkpoints/short/check/merged       # Transformers: the same tokens again

For the base and for a merged checkpoint. They came apart for this family elsewhere (a KL of 0.95 with packed batches), and a merged
checkpoint is saved as a text-only model, which the engine loads through another class than the base.
"""

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stopping import short_common as s  # noqa: E402
from evaluation import chat  # noqa: E402
from stopping import settle_common as c  # noqa: E402

LIMIT = 0.10         # mean difference of a token's log-probability, in nats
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


def main():
    what, merged = sys.argv[1:]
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
