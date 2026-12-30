"""The fixed limits: the base's own replies cut after 2k ... 32k thinking tokens and made to answer. GPU (short answers only).

    python stopping/short_cap.py

An arm has to beat this at the same number of tokens; otherwise "stop after n tokens" does as well and needs no training.
Writes <root>/first/cap.jsonl: id, sample, cap, tokens, correct. A reply whose thinking ends before the limit is not in it: it stays as it is.
"""

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stopping import short_common as s  # noqa: E402
from evaluation import chat  # noqa: E402
from stopping import settle_common as c  # noqa: E402

OUT = s.ROOT / "first" / "cap.jsonl"


def right(question, answer):
    if question["task"] == "multiple_choice":
        return bool(answer) and answer == str(question["answer"]).strip().upper()
    return c.same_answer("math_boxed", answer, str(question["answer"]))


def main():
    base = s.ROOT / "first" / "base.jsonl"
    c.claim(OUT, base=c.digest(base), caps=s.PLAN["caps"], samples=s.PLAN["cap_samples"])
    questions = {r["id"]: r for r in c.read_rows(s.ROOT / "pool" / "dev.jsonl")}
    have = {(r["id"], r["sample"], r["cap"]) for r in c.read_rows(OUT)}
    tokenizer = c.tokenizer_of()
    jobs = []
    for r in c.read_rows(base):
        if r["sample"] < s.PLAN["cap_samples"]:
            q = questions[r["id"]]
            for cap in s.PLAN["caps"]:
                if c.thinking_end(r) > cap and (r["id"], r["sample"], cap) not in have:
                    ids = c.closing(tokenizer, r["token_ids"][:cap], "newline", c.HEADER[q["task"]])
                    jobs.append(((r["id"], r["sample"], cap, len(ids)), chat.prompt_ids(tokenizer, q["prompt"]) + ids, c.read_settings(q["task"])))
    print(f"{len(have)} there, {len(jobs)} to go", flush=True)
    if not jobs:
        c.appender(OUT).close()
        return False
    engine = c.Stream(max(len(ids) for _, ids, _ in jobs) + 64, 64)
    with c.appender(OUT) as stream:
        def done(key, output):
            q = questions[key[0]]
            stream.write(json.dumps({"id": key[0], "sample": key[1], "cap": key[2], "tokens": key[3] + len(output.token_ids),
                                     "correct": right(q, c.answer_of(q["task"], output.text))}) + "\n")
            stream.flush()
        engine.run(jobs, done, "forced answers", len(jobs))
    return True


if __name__ == "__main__":
    if main():
        chat.leave()
