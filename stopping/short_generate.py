"""Replies of the base or of an arm, each stored the moment it is finished. GPU.

    python stopping/short_generate.py --data runs/short/pool/dev.jsonl --out runs/short/first/B.jsonl --domains math choice \
        --samples 4 --cap test --sampling chosen --purpose first --model checkpoints/short/B/merged

The file remembers model, sampling, cap and seeds and refuses others. What is there is not made again. --cap train is the limit that
the stage "measure" chose. The seed names purpose, question and sample, not the model: every arm meets the same draws.
"""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stopping import short_common as s  # noqa: E402
from evaluation import chat  # noqa: E402
from stopping import settle_common as c, settle_generate as g  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--domains", nargs="+", choices=("math", "choice", "code"), default=("math", "choice", "code"))
    parser.add_argument("--samples", type=int, required=True)
    parser.add_argument("--cap", choices=("test", "train"), required=True)
    parser.add_argument("--sampling", choices=("plain", "penalty", "chosen"), required=True)
    parser.add_argument("--purpose", required=True)
    parser.add_argument("--model")
    parser.add_argument("--concise", action="store_true")
    a = parser.parse_args()
    tokenizer = c.tokenizer_of()
    close_id = chat.think_ids(tokenizer)[1]
    cap = s.PLAN["cap_test"] if a.cap == "test" else s.settings()["cap_train"]
    draw = s.sampling(a.sampling, tokenizer)
    rows = [r for r in c.read_rows(a.data) if r["domain"] in a.domains]
    c.claim(a.out, model=c.model_identity(a.model), sampling=draw, cap=cap, seeds=a.purpose, added=g.CONCISE if a.concise else "", questions=c.digest(a.data))
    have = c.keyed(c.read_rows(a.out), a.out)
    todo = [(r, k) for r in rows for k in range(a.samples) if (r["id"], k) not in have]
    print(f"{a.out}: {len(have)} replies there, {len(todo)} to go", flush=True)
    if not todo:
        c.appender(a.out).close()
        return False
    prompts = {r["id"]: chat.prompt_ids(tokenizer, g.asked(r, a.concise)) for r in rows}
    engine = c.Stream(cap + max(map(len, prompts.values())), c.seqs_for(cap), a.model)
    jobs = (((r["id"], k), prompts[r["id"]], dict(draw, max_tokens=cap, seed=c.seed_of(a.purpose, r["id"], k))) for r, k in todo)
    with c.appender(a.out) as stream:
        def done(key, output):
            stream.write(json.dumps(g.record({"id": key[0]}, key[1], output, close_id)) + "\n")
            stream.flush()
        tokens, seconds = engine.run(jobs, done, "replies", len(todo))
    with c.appender(s.ROOT / "speed.jsonl") as stream:
        stream.write(json.dumps({"file": a.out.name, "replies": len(todo), "tokens": tokens, "seconds": round(seconds)}) + "\n")
    return True


if __name__ == "__main__":
    if main():
        chat.leave()
