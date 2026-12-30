"""Replies of a model on a question file, each stored the moment it is finished. GPU only; grading is separate.

    python stopping/settle_generate.py --data runs/settle/test.jsonl --out runs/settle/test/base_a.jsonl \
        --sampling test --cap 32768 --samples 8
    python stopping/settle_generate.py ... --model checkpoints/settle/s0/merged --force-capped

A question row may say itself which samples it wants ("want": [first, count]); otherwise --first-sample and
--samples hold for all, up to the row's own limit ("most"). The file remembers model, sampling and cap: another model's
replies are refused. Replies already in the file are not made again. When nothing is left the engine is not
even loaded. Questions with long base thinking go first: at the end of a run the card then waits for short
replies, not for a single long one.

Grading runs afterwards on the processor (stopping/settle_grade.py), so the card never waits for it and programs
are not judged next to a busy engine.

--force-capped (MATH-500): replies that ran into the cap are made to answer in at most 16 tokens, Settle's "forced"
scoring, by the same engine; they go to <out without .jsonl>.forced.jsonl.
"""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation import chat  # noqa: E402
from stopping import settle_common as c  # noqa: E402


CONCISE = "Think as briefly as you can: only the steps you need, and answer as soon as you are sure."


def asked(row, concise):
    """The question's messages, with the request to be brief at the end of the last one."""
    if not concise:
        return row["prompt"]
    *before, last = row["prompt"]
    return [*before, {**last, "content": last["content"] + "\n\n" + CONCISE}]


def wanted(rows, first, count):
    for row in sorted(rows, key=lambda r: -r.get("base_thinking", 0)):
        start, number = row.get("want", (first, count))
        for sample in range(start, min(start + number, row.get("most", start + number))):
            yield row, sample


def record(row, sample, output, close_id):
    ids = list(output.token_ids)
    closed = close_id in ids
    return {"id": row["id"], "sample": sample, "tokens": len(ids), "closed": closed,
            "thinking_tokens": ids.index(close_id) + 1 if closed else len(ids),
            "finished": output.finish_reason == "stop", "token_ids": ids}


def forced_path(out):
    return Path(str(out)[:-len(".jsonl")] + ".forced.jsonl")


def forced_jobs(tokenizer, rows, replies, form):
    """A capped reply still thinking is closed; one capped inside its answer gets the answer line alone."""
    questions = {r["id"]: r for r in rows}
    for reply in replies:
        if reply["finished"]:
            continue
        q = questions[reply["id"]]
        header = c.HEADER[q["task"]]
        ids = (reply["token_ids"] + tokenizer.encode(header, add_special_tokens=False) if reply["closed"]
               else c.closing(tokenizer, reply["token_ids"], form, header))
        yield (reply["id"], reply["sample"]), chat.prompt_ids(tokenizer, q["prompt"]) + ids, c.read_settings(q["task"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="The jsonl file of the replies")
    parser.add_argument("--sampling", choices=("test", "train", "math500"), required=True)
    parser.add_argument("--cap", type=int, required=True)
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--first-sample", type=int, default=0)
    parser.add_argument("--model", help="A merged checkpoint or a Hub name (default: the base model)")
    parser.add_argument("--revision")
    parser.add_argument("--purpose", help="Part of the seed (default: the sampling's name). Screening has its own, so that "
                                          "the replies a question was chosen by never return as measurements")
    parser.add_argument("--bucket", help="Only the questions of this length bucket")
    parser.add_argument("--concise", action="store_true", help="Ask for brief thinking in the prompt (a side arm of the study)")
    parser.add_argument("--force-capped", action="store_true")
    parser.add_argument("--form", type=Path, default=c.ROOT / "form.json")
    arguments = parser.parse_args()

    rows = [r for r in c.read_rows(arguments.data) if not arguments.bucket or r["bucket"] == arguments.bucket]
    c.claim(arguments.out, model=c.model_identity(arguments.model, arguments.revision), sampling=c.SAMPLING[arguments.sampling],
            cap=arguments.cap, seeds=arguments.purpose or arguments.sampling, added=CONCISE if arguments.concise else "")
    have = c.keyed(c.read_rows(arguments.out), arguments.out)
    todo = [(r, s) for r, s in wanted(rows, arguments.first_sample, arguments.samples) if (r["id"], s) not in have]
    forced = c.keyed(c.read_rows(forced_path(arguments.out)))
    open_forced = arguments.force_capped and any(not r["finished"] and k not in forced for k, r in have.items())
    print(f"{arguments.out}: {len(have)} replies there, {len(todo)} to go", flush=True)
    if not todo and not open_forced:
        c.appender(arguments.out).close()
        return False

    tokenizer = c.tokenizer_of()
    close_id = chat.think_ids(tokenizer)[1]
    prompts = {r["id"]: chat.prompt_ids(tokenizer, asked(r, arguments.concise)) for r in rows}
    engine = c.Stream(arguments.cap + max(map(len, prompts.values())) + 64, c.seqs_for(arguments.cap),
                      arguments.model, arguments.revision)
    questions = {r["id"]: r for r in rows}
    # the seed names the purpose and the question, not the model: adapters face the same draws as the base
    jobs = (((r["id"], s), prompts[r["id"]],
             dict(c.SAMPLING[arguments.sampling], max_tokens=arguments.cap, seed=c.seed_of(arguments.purpose or arguments.sampling, r["id"], s)))
            for r, s in todo)
    with c.appender(arguments.out) as stream:
        def done(key, output):
            stream.write(json.dumps(record(questions[key[0]], key[1], output, close_id)) + "\n")
            stream.flush()
        engine.run(jobs, done, "replies", len(todo))
    if arguments.force_capped:
        form = json.loads(arguments.form.read_text())["form"]
        replies = [r for r in c.read_rows(arguments.out) if (r["id"], r["sample"]) not in forced]
        with c.appender(forced_path(arguments.out)) as stream:
            def answered(key, output):
                stream.write(json.dumps({"id": key[0], "sample": key[1], "tokens": len(output.token_ids),
                                         "answer": c.answer_of(questions[key[0]]["task"], output.text)}) + "\n")
                stream.flush()
            engine.run(forced_jobs(tokenizer, rows, replies, form), answered, "forced answers")
    return True


if __name__ == "__main__":
    if main():
        chat.leave()        # stops the engine; its own teardown can hang
