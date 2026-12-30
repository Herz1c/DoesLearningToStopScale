"""Grades the replies of stopping/settle_generate.py. Processor only.

    python stopping/settle_grade.py --data runs/settle/test.jsonl --replies runs/settle/test/base_a.jsonl

Writes <replies without .jsonl>.grades.jsonl: id, sample, correct (the strict grade and a finished reply: a capped
answer is wrong), knows, tokens, thinking_tokens, closed, finished, closes (how many </think>). The reports read
only this small file. Graded replies are not graded again.

Before any program is judged, 24 trivial right programs must pass: on 2026-11-21 a judge on a busy machine failed
304 of 359 right programs. If they do not, this stops with an error instead of writing wrong grades.
"""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation import chat  # noqa: E402
from stopping import settle_common as c  # noqa: E402
from stopping.grading import grade  # noqa: E402

BATCH = 400


def grades_path(replies):
    return Path(str(replies)[:-len(".jsonl")] + ".grades.jsonl")


def judge_works():
    from stopping.long_tasks import run_io
    program, tests = "print(sum(map(int, input().split())))\n", [{"input": "2 3\n", "output": "5\n"}] * 3
    passed = sum(bool(v[0]) for v in run_io([(k, program, tests) for k in range(24)], retry=False).values())
    if passed < 24:
        raise SystemExit(f"the judge passes only {passed} of 24 trivial programs: machine too busy or sandbox broken "
                         "(try JUDGE_WORKERS=2); nothing was graded")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--replies", type=Path, required=True)
    arguments = parser.parse_args()

    questions = {r["id"]: r for r in c.read_rows(arguments.data)}
    out = grades_path(arguments.replies)
    have = c.keyed(c.read_rows(out), out)
    todo = [r for key, r in c.keyed(c.read_rows(arguments.replies), arguments.replies).items()
            if key not in have and r["id"] in questions]
    print(f"{out}: {len(have)} graded, {len(todo)} to go", flush=True)
    tokenizer = c.tokenizer_of()
    close_id = chat.think_ids(tokenizer)[1]
    if any(questions[r["id"]]["task"] == "code_io" for r in todo):
        judge_works()
    with c.appender(out) as stream:
        for start in range(0, len(todo), BATCH):
            batch = todo[start:start + BATCH]
            texts = [chat.whole_reply(tokenizer, tokenizer.decode(r["token_ids"], skip_special_tokens=True)) for r in batch]
            for r, (strict, knows) in zip(batch, grade([(questions[r["id"]], t) for r, t in zip(batch, texts)])):
                stream.write(json.dumps({
                    **{k: r[k] for k in ("id", "sample", "tokens", "thinking_tokens", "closed", "finished")},
                    "correct": bool(strict) and r["finished"], "knows": bool(knows),
                    "closes": r["token_ids"].count(close_id)}) + "\n")
            stream.flush()
            print(f"{start + len(batch)}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
