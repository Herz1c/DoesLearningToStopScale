"""Grades the replies of stopping/settle_generate.py. Processor only.

    python stopping/settle_grade.py --data runs/settle/lists/test.jsonl --replies runs/settle/test/base_a.jsonl

Writes <replies without .jsonl>.grades.jsonl: id, sample, correct (right, finished, and the thinking closed exactly once -
the same for mathematics, choice and code; programs also in exactly one code block), knows (the last answer alone is right), status, tokens, thinking_tokens, closed, finished, closes (how many </think>). The reports read
only this small file. Graded replies are not graded again; a grade remembers its reply, and one whose reply has changed stops this.

Programs go through stopping/settle_judge.py, which tells a wrong program from a judge that did not work: on 2026-11-21 a
judge on a busy machine failed 304 of 359 right programs. Programs out of time run once more, one at a time.
"""

import argparse
import collections
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation import chat  # noqa: E402
from stopping import settle_common as c  # noqa: E402

BATCH = 400


def grades_path(replies):
    return Path(str(replies)[:-len(".jsonl")] + ".grades.jsonl")


def identity(reply):
    """Everything of a reply that its grade or the report counts."""
    return c.fingerprint([reply[k] for k in ("token_ids", "tokens", "thinking_tokens", "closed", "finished")])


def grade_batch(pairs):
    """[(question, whole reply)] -> [(strict, knows, status)]."""
    from stopping.grading import grade
    from stopping.long_tasks import BLOCK
    from stopping.settle_judge import judge
    results, programs, blocks = [None] * len(pairs), [], {}
    other = [k for k, (q, _) in enumerate(pairs) if q["task"] != "code_io"]
    for k, (strict, knows) in zip(other, grade([pairs[k] for k in other])):
        results[k] = (bool(strict), bool(knows), "PASS" if knows else "WRONG")
    for k, (q, text) in enumerate(pairs):
        if q["task"] == "code_io":
            blocks[k] = BLOCK.findall(text.split("</think>")[-1])
            if blocks[k]:
                programs.append((str(k), blocks[k][-1], q["tests"]))
            else:
                results[k] = (False, False, "NO PROGRAM")
    for key, verdict in judge(programs, first_failure=True, quiet=1).items():
        right = verdict["status"] == "PASS"
        results[int(key)] = (right and len(blocks[int(key)]) == 1, right, verdict["status"])
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--replies", type=Path, required=True)
    arguments = parser.parse_args()

    questions = {r["id"]: r for r in c.read_rows(arguments.data)}
    out = grades_path(arguments.replies)
    c.claim(out, questions=c.digest(arguments.data))        # answers and tests, not only their ids
    have, replies = c.keyed(c.read_rows(out), out), c.keyed(c.read_rows(arguments.replies), arguments.replies)
    other = [key for key, g in have.items() if key not in replies or g["reply"] != identity(replies[key])]
    if other:
        raise SystemExit(f"{out}: {len(other)} grades belong to other replies than the ones in {arguments.replies} now (e.g. {other[0]}). Delete the grades if the replies are right")
    todo = [r for key, r in replies.items() if key not in have and r["id"] in questions]
    print(f"{out}: {len(have)} graded, {len(todo)} to go", flush=True)
    tokenizer = c.tokenizer_of()
    close_id = chat.think_ids(tokenizer)[1]
    if any(questions[r["id"]]["task"] == "code_io" for r in todo):
        from stopping.long_tasks import judge_workers
        from stopping.settle_judge import require
        require(judge_workers())
    seen = collections.Counter()
    with c.appender(out) as stream:
        for start in range(0, len(todo), BATCH):
            batch = todo[start:start + BATCH]
            pairs = [(questions[r["id"]], chat.whole_reply(tokenizer, tokenizer.decode(r["token_ids"], skip_special_tokens=True))) for r in batch]
            for r, (strict, knows, status) in zip(batch, grade_batch(pairs)):
                seen[status] += 1
                closes = r["token_ids"].count(close_id)
                stream.write(json.dumps({
                    **{k: r[k] for k in ("id", "sample", "tokens", "thinking_tokens", "closed", "finished")},
                    "correct": strict and r["finished"] and closes == 1, "knows": knows, "status": status, "closes": closes,
                    "reply": identity(r)}) + "\n")
            stream.flush()
            print(f"{start + len(batch)}/{len(todo)}", flush=True)
    print("status:", dict(seen))


if __name__ == "__main__":
    main()
