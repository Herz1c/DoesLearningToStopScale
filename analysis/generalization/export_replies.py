"""One row per scored reply, for recomputing the numbers of REPORT.md without the raw output (935 MB, not in the repository).

    python analysis/generalization/export_replies.py        # reads runs/, writes rounds/replies.csv

round      "stored" for the base draws of the earlier experiments, otherwise the round of prompt_screen.py or long_test.py
qid        set:number. trn questions are training questions and enter no evaluation; the sealed confirmation set is absent
correct    as graded; a reply whose thinking never closes (closed = 0) counts as wrong in every result, whatever it says here
thinking   thinking tokens; tokens = thinking and answer
"""

import csv
import json
from pathlib import Path

import prompt_screen as p

FIELDS = ["round", "qid", "domain", "arm", "sample", "thinking", "tokens", "correct", "closed", "finished"]


def line(name, qid, domain, arm, r):
    return [name, qid, domain, arm, r["sample"], r["thinking_tokens"], r["tokens"],
            int(bool(r["correct"])), int(bool(r["closed"])), int(bool(r["finished"]))]


def stored():
    split = json.loads(p.SPLIT.read_text())
    part = {q: name for name, key in (("sel", "selection"), ("trn", "training")) for q in split[key]}
    paths = {**p.BASE, **{name: p.STOP / f"{name}/base/rollouts.jsonl" for name in ("e0", "e1")}}
    for name, path in paths.items():
        for r in map(json.loads, Path(path).open(encoding="utf-8")):
            group = part.get(r["question_id"]) if name == "sel" else name
            if group:
                yield line("stored", f"{group}:{r['question_id']}", r["domain"], "base", r)


def rounds():
    for path in sorted(p.OUT.glob("*/gen/rollouts.jsonl")):
        name = path.parent.parent.name
        rows = p.read(path.parent.parent / "arms.jsonl")
        for r in map(json.loads, path.open(encoding="utf-8")):
            row = rows[r["question_id"]]
            yield line(name, row["qid"], row["domain"], row["arm"], r)


if __name__ == "__main__":
    target = Path(__file__).parent / "rounds/replies.csv"
    with target.open("w", newline="", encoding="utf-8") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(FIELDS)
        out.writerows(stored())
        out.writerows(rounds())
    print(f"{sum(1 for _ in target.open()) - 1} replies, {target.stat().st_size / 1e6:.1f} MB")
