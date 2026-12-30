"""Replies of the base or of an arm, each stored the moment it is finished. GPU.

    python stopping/short_generate.py --data runs/short/pool/dev.jsonl --out runs/short/first/B.jsonl --domains math choice \
        --samples 4 --cap test --sampling chosen --purpose first --model checkpoints/short/B/merged

The file remembers model, sampling, cap and seeds and refuses others. What is there is not made again. --cap train is the limit that
the stage "measure" chose. The seed names purpose, question and sample, not the model: every arm meets the same draws.

--once (arm F) allows a reply one </think>. The first request ends there and is kept in <out>.thinking.jsonl; a second one goes on from it with
</think> forbidden. Whatever the model still thinks after it stays in the reply and in its count of tokens.
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stopping import short_common as s  # noqa: E402
from evaluation import chat  # noqa: E402
from stopping import settle_common as c, settle_generate as g  # noqa: E402


def first_part(output, close_id):
    """(token ids, closed) of a request that had to end at </think>. The engine names the token it stopped at; it belongs to the reply."""
    ids = list(output.token_ids)
    closed = output.finish_reason == "stop" and (output.stop_reason == close_id or ids[-1:] == [close_id])
    return ids + ([close_id] if closed and ids[-1:] != [close_id] else []), closed


def once(a, engine, todo, prompts, draw, cap, close_id, store):
    """Both requests for every reply. Returns tokens and seconds."""
    path = Path(f"{str(a.out)[:-len('.jsonl')]}.thinking.jsonl")
    c.claim(path, of=json.loads(Path(f"{a.out}.made.json").read_text()))
    parts = c.keyed(c.read_rows(path), path)
    first = dict(draw, stop_token_ids=[*draw["stop_token_ids"], close_id])
    jobs = [((r["id"], k), prompts[r["id"]], dict(first, max_tokens=cap, seed=c.seed_of(a.purpose, r["id"], k))) for r, k in todo if (r["id"], k) not in parts]
    with c.appender(path) as stream:
        def thought(key, output):
            ids, closed = first_part(output, close_id)
            parts[key] = {"id": key[0], "sample": key[1], "token_ids": ids, "closed": closed, "finish_reason": output.finish_reason}
            stream.write(json.dumps(parts[key]) + "\n")
            stream.flush()
        tokens, seconds = engine.run(jobs, thought, "thinking", len(jobs))
    jobs = []
    for r, k in todo:
        part = parts[r["id"], k]
        if part["closed"] and len(part["token_ids"]) < cap:
            jobs.append(((r["id"], k), prompts[r["id"]] + part["token_ids"], dict(draw, max_tokens=cap - len(part["token_ids"]), logit_bias={close_id: -100.0},
                                                                              seed=c.seed_of(f"{a.purpose}.answer", r["id"], k))))
        else:
            store((r["id"], k), SimpleNamespace(token_ids=part["token_ids"], finish_reason="length" if part["closed"] else part["finish_reason"]))

    def answered(key, output):
        store(key, SimpleNamespace(token_ids=parts[key]["token_ids"] + list(output.token_ids), finish_reason=output.finish_reason))
    more, longer = engine.run(jobs, answered, "answers", len(jobs))
    return tokens + more, seconds + longer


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
    parser.add_argument("--once", action="store_true")
    a = parser.parse_args()
    tokenizer = c.tokenizer_of()
    close_id = chat.think_ids(tokenizer)[1]
    cap = s.PLAN["cap_test"] if a.cap == "test" else s.settings()["cap_train"]
    draw = s.sampling(a.sampling, tokenizer)
    rows = [r for r in c.read_rows(a.data) if r["domain"] in a.domains]
    c.claim(a.out, model=c.model_identity(a.model), sampling=draw, cap=cap, seeds=a.purpose, added=g.CONCISE if a.concise else "", once=a.once, questions=c.digest(a.data))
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
        tokens, seconds = once(a, engine, todo, prompts, draw, cap, close_id, done) if a.once else engine.run(jobs, done, "replies", len(todo))
    with c.appender(s.ROOT / "speed.jsonl") as stream:
        stream.write(json.dumps({"file": a.out.name, "replies": len(todo), "tokens": tokens, "seconds": round(seconds)}) + "\n")
    return True


if __name__ == "__main__":
    if main():
        chat.leave()
