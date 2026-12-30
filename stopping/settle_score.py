"""log p(</think>) of several models at the labelled boundaries of base chains (the same-question signal). GPU.

    python stopping/settle_score.py --data runs/settle/lists/test.jsonl --replies runs/settle/test/base_a.jsonl \
        --labels runs/settle/test/labels.jsonl --out runs/settle/test/scores base= s0=checkpoints/settle/s0/merged

One pass over each chain, up to its last boundary that can enter a pair; models one after the other in one job. Writes
<out>/<name>.jsonl: id, sample, cuts, scores. A name whose file is complete is skipped.
"""

import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation import chat  # noqa: E402
from stopping import settle_common as c  # noqa: E402


def scores(model, ids, places, close_id):
    """log p(</think>) after each of the first `places` tokens of ids."""
    import torch
    with torch.no_grad():
        hidden = model.model(input_ids=ids[:, :max(places)], use_cache=False).last_hidden_state[0]
        rows = hidden[torch.tensor([p - 1 for p in places], device=hidden.device)]
        return torch.log_softmax(model.lm_head(rows).float(), -1)[:, close_id].tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="+", help="name=path; an empty path is the base model; path@revision for a Hub model")
    for name in ("data", "replies", "labels", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    a = parser.parse_args()
    import torch
    from transformers import AutoModelForCausalLM
    tokenizer = c.tokenizer_of()
    close_id = chat.think_ids(tokenizer)[1]
    questions = {r["id"]: r for r in c.read_rows(a.data)}
    replies = c.keyed(c.read_rows(a.replies))
    low, high = c.PLAN["deep"]
    chains = []
    for r in c.read_rows(a.labels):
        cuts = [cut for cut in r["cuts"] if low <= cut <= high]
        if cuts and questions[r["id"]]["bucket"] == "8-32k":
            chains.append((r, cuts, chat.prompt_ids(tokenizer, questions[r["id"]]["prompt"])))
    for item in a.models:
        name, _, path = item.partition("=")
        path, _, revision = path.partition("@")
        out = a.out / f"{name}.jsonl"
        c.claim(out, model=c.model_identity(path, revision or None), depth=[low, high], labels=c.digest(a.labels))
        have = c.keyed(c.read_rows(out), out)
        todo = [x for x in chains if (x[0]["id"], x[0]["sample"]) not in have]
        print(f"{name}: {len(have)} chains there, {len(todo)} to go", flush=True)
        if not todo:
            c.appender(out).close()
            continue
        path, revision = (path, revision or None) if path else (c.MODEL, c.MODEL_REVISION)
        model = AutoModelForCausalLM.from_pretrained(path, revision=revision, dtype=torch.bfloat16).to(c.DEVICE).eval()
        started = spoke = time.monotonic()
        with c.appender(out) as stream:
            for k, (r, cuts, prompt) in enumerate(todo):
                ids = torch.tensor([prompt + replies[(r["id"], r["sample"])]["token_ids"][:cuts[-1]]], device=c.DEVICE)
                values = scores(model, ids, [len(prompt) + cut for cut in cuts], close_id)
                stream.write(json.dumps({"id": r["id"], "sample": r["sample"], "cuts": cuts, "scores": values}) + "\n")
                stream.flush()
                if time.monotonic() - spoke > 60:
                    spoke = time.monotonic()
                    print(f"{name}: {k + 1}/{len(todo)}, {(spoke - started) / 60:.0f} min", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
