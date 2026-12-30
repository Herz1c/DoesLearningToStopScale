"""From the bank to the examples of the six arms (SHORT_CHAINS.md, "Arms"). Processor only.

    python stopping/short_bank.py

Reads <root>/bank/own.jsonl (8 ordinary replies a question), concise.jsonl (4 with the request to be brief) and their grades; writes
<root>/bank/examples.jsonl (one row a question: what each arm would learn from it), bank.json and bank.md.

Only questions whose 8 ordinary replies all ended inside the limit can carry a target. Otherwise the limit itself would have picked the
short replies, and even arm A would teach shortness. "matched": a right one among the first 4 ordinary and among the 4 brief replies,
so that A, B and E learn from the same questions with the same chance of finding one.
"""

import collections
import json
from pathlib import Path
import random
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stopping import short_common as s  # noqa: E402
from stopping import settle_common as c, settle_grade  # noqa: E402


def choose(question, own, concise):
    """own, concise: [(reply, right)] by sample. The row of one question."""
    pick = own[:s.PLAN["pick"]]
    rng = random.Random(f"short:pick:{question}")
    right, brief = [r for r, ok in pick if ok], [r for r, ok in concise if ok]
    inside = all(r["finished"] for r, _ in own)
    matched = inside and bool(right) and bool(brief)
    shortest = lambda rows: min(rows, key=lambda r: (r["tokens"], r["sample"]))  # noqa: E731
    a = rng.choice(right) if matched else None
    return {"id": question, "right": sum(ok for _, ok in own), "inside": inside, "matched": matched,
            "reliable": matched and sum(ok for _, ok in own) >= s.PLAN["reliable"],
            "target": {"A": a["token_ids"], "B": shortest(right)["token_ids"], "E": shortest(brief)["token_ids"]} if matched else None,
            "keep": (a or rng.choice([r for r, _ in pick]))["token_ids"]}


def make_up(rows, own, concise):
    """Smoke runs only: inside their short limits hardly a reply of the real model ends, and without targets nothing after this would be tried.
    So the first questions get targets from whatever replies there are, right or not."""
    need = max(s.PLAN["min_matched"], s.PLAN["group"]) + 1
    for r in [r for r in rows if not r["reliable"]][:max(0, need - sum(r["reliable"] for r in rows))]:
        ordinary, brief = ([x["token_ids"] for x, _ in t[r["id"]]] for t in (own, concise))
        r.update(matched=True, reliable=True, target={"A": ordinary[0], "B": min(ordinary, key=len), "E": min(brief, key=len)})
        print(f"SMOKE: made-up targets for {r['id']}")


def table(name, count):
    path = s.ROOT / "bank" / f"{name}.jsonl"
    replies, grades = c.keyed(c.read_rows(path), path), c.keyed(c.read_rows(settle_grade.grades_path(path)))
    found = collections.defaultdict(list)
    for key in sorted(replies):
        if key[1] < count:
            found[key[0]].append((replies[key], grades[key]["correct"]))
    if any(len(v) != count for v in found.values()):
        raise SystemExit(f"{path}: not every question has its {count} replies")
    return found


def main():
    questions = {r["id"]: r for r in c.read_rows(s.ROOT / "pool" / "train.jsonl")}
    own, concise = table("own", s.PLAN["own"]), table("concise", s.PLAN["concise"])
    if set(own) != set(questions) or set(concise) != set(questions):
        raise SystemExit("the bank does not cover the training questions")
    rows = [dict(choose(q, own[q], concise[q]), domain=questions[q]["domain"], prompt=questions[q]["prompt"]) for q in sorted(questions)]
    if c.SMOKE:
        make_up(rows, own, concise)
    matched = [r for r in rows if r["matched"]]
    lengths = {arm: [len(r["target"][arm]) for r in matched] for arm in ("A", "B", "E")}
    ratio = {arm: round(sum(lengths[arm]) / max(1, sum(lengths["A"])), 3) for arm in lengths}
    count = lambda key: dict(collections.Counter(r["domain"] for r in rows if r[key]))  # noqa: E731
    summary = {"questions": len(rows), "inside": count("inside"), "matched": count("matched"), "reliable": count("reliable"), "length_against_A": ratio,
               "median_tokens": {arm: statistics.median(v) if v else None for arm, v in lengths.items()}, "limit": s.settings()["cap_train"]}
    text = (f"# Bank\n\nLimit {summary['limit']} tokens, {len(rows)} questions.\n\n| | math | choice |\n| --- | ---: | ---: |\n"
            + "".join(f"| {label} | {summary[k].get('math', 0)} | {summary[k].get('choice', 0)} |\n" for k, label in
                      (("inside", "all ordinary replies end inside the limit"), ("matched", "carry a target (A, B, C, C2, E)"), ("reliable", "of them right at least "
                       f"{s.PLAN['reliable']} of {s.PLAN['own']} times (targets of D)")))
            + "\n| Target | median tokens | total against A |\n| --- | ---: | ---: |\n"
            + "".join(f"| {arm} | {summary['median_tokens'][arm]} | {ratio[arm]} |\n" for arm in lengths))
    (s.ROOT / "bank.md").write_text(text, encoding="utf-8")
    c.write_rows(s.ROOT / "bank" / "examples.jsonl", rows)
    (s.ROOT / "bank.json").write_text(json.dumps(summary, indent=1))
    print(text)
    if len(matched) < s.PLAN["min_matched"] or not any(r["reliable"] for r in rows):
        raise c.Ends(f"only {len(matched)} questions carry a target, {s.PLAN['min_matched']} are needed: as written down, the experiment stops here")


if __name__ == "__main__":
    main()
