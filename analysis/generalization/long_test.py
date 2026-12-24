"""Does gate2_close lose accuracy on long questions? A test on about 400 new ones; rules in rounds/long1/PLAN.md.

    python analysis/generalization/long_test.py prepare --round long1     # one base draw for 480 unused questions, and
                                                                          # all draws for the long ones of e0 and e1
    WAVE=660 SEED=80000 bash analysis/generalization/prompt_screen.sh long1
    python analysis/generalization/long_test.py prepare --round long2     # all draws for the long ones among the 480
    WAVE=760 SEED=90000 bash analysis/generalization/prompt_screen.sh long2
    python analysis/generalization/long_test.py report

The questions are the mathematics and program tasks of data/long_full_all.jsonl that are in no other set (qid "full:LINE"),
and those of the sets e0 and e1 of the earlier stop-point experiments ("e0:N", "e1:N"). None was used to train or choose
gate2_close. The sealed confirmation set is read only to leave its questions out.

A question is long if ONE base draw, the choosing draw, has 8000 or more thinking tokens. That draw is never compared with
anything: a question picked for a long draw is on average shorter, and right more often, the next time.
"""

import argparse
import collections
import json
from pathlib import Path
import random
import re

import numpy as np

import prompt_screen as p

POOL = p.ROOT / "data/long_full_all.jsonl"
INPUTS = p.STOP / "inputs"
MODEL = "gate2_close/step50"
ARM, CHOOSE, FRESH = f"distilled {MODEL}", "base, choosing draw", "base, compared"
DRAWS = 3                                       # per side and question; e0 and e1 have one of the base's stored
DOMAINS = ("math", "code")


def text_of(row):
    return re.sub(r"\s+", " ", row["prompt"][-1]["content"]).strip().lower()


def questions():
    """{qid: row} of every question the test may use."""
    other = {name: p.read(INPUTS / f"{name}.jsonl") for name in ("cal", "old_val", "dev", "confirm", "e0", "e1")}
    taken = {text_of(r) for name in ("cal", "old_val", "dev", "confirm") for r in other[name]}
    found, seen = {}, set(taken)
    for name, rows in (("e0", other["e0"]), ("e1", other["e1"]), ("full", p.read(POOL))):
        for k, r in enumerate(rows):
            if r["domain"] in DOMAINS and text_of(r) not in seen:
                seen.add(text_of(r))
                found[f"{name}:{k}"] = r
    return found


def stored():
    """{qid: [draw 0, draw 1]} of the base for e0 and e1."""
    found = collections.defaultdict(dict)
    for name in ("e0", "e1"):
        for r in p.read(p.STOP / f"{name}/base/rollouts.jsonl"):
            found[f"{name}:{r['question_id']}"][r["sample"]] = draw_of(r)
    return {q: [d[0], d[1]] for q, d in found.items()}


def draw_of(r):
    return {**{k: r[k] for k in p.KEEP}, "correct": bool(r["correct"] and r["closed"]), "open": not r["closed"]}


def generated():
    """{qid: {arm: [draws]}} from the rounds of this test, and whether all their programs are judged."""
    found, judged = collections.defaultdict(lambda: collections.defaultdict(list)), True
    for path in sorted(p.OUT.glob("long*/gen/rollouts.jsonl")):
        rows = p.read(path.parent.parent / "arms.jsonl")
        judged &= (path.parent / ".judged").exists()
        for line in path.open(encoding="utf-8"):
            if line.strip().endswith("}"):
                r = json.loads(line)
                row = rows[r["question_id"]]
                assert r["prompt"] == row["prompt"]
                found[row["qid"]][row["arm"]].append(draw_of(r))
    return found, judged


def is_long(draw):
    return draw["thinking_tokens"] >= 8000


def rows_for(q, row, base_draws):
    return ([{**row, "arm": FRESH, "qid": q} for _ in range(base_draws)]
            + [{**row, "adapter": f"checkpoints/distill/{MODEL}", "arm": ARM, "qid": q} for _ in range(DRAWS)])


def prepare(arguments):
    pool, rng = questions(), random.Random(15)
    free = [q for q in pool if q.startswith("full:")]
    if arguments.round == "long1":
        base = stored()
        first = [{**pool[q], "arm": CHOOSE, "qid": q} for q in free]
        then = [r for q in pool if q in base and is_long(base[q][0]) for r in rows_for(q, pool[q], DRAWS - 1)]
    else:
        choosing = {q: d[CHOOSE][0] for q, d in generated()[0].items() if CHOOSE in d}
        if set(choosing) != set(free):
            raise SystemExit(f"{len(choosing)} of {len(free)} choosing draws are there")
        first, then = [], [r for q in free if is_long(choosing[q]) for r in rows_for(q, pool[q], DRAWS)]
    rng.shuffle(first)
    rng.shuffle(then)
    folder = p.OUT / arguments.round
    folder.mkdir(parents=True, exist_ok=True)
    path, text = folder / "arms.jsonl", "".join(json.dumps(r) + "\n" for r in first + then)
    if (folder / "gen/rollouts.jsonl").exists() and path.read_text(encoding="utf-8") != text:
        raise SystemExit(f"{path} would change but replies for it exist")
    path.write_text(text, encoding="utf-8")
    long = {r["qid"] for r in then}
    print(f"{path}: {len(first)} choosing draws, {len(then)} rows for {len(long)} long questions",
          dict(collections.Counter(pool[q]["domain"] for q in long)))


def report(arguments):
    pool, base = questions(), stored()
    found, judged = generated()
    if not judged and not arguments.unjudged:
        raise SystemExit("some programs are not judged yet")
    new = {}
    for q, arms in found.items():
        if q not in base and not is_long(arms[CHOOSE][0]):
            continue
        reference = ([base[q][1]] if q in base else []) + arms[FRESH]
        if len(reference) == DRAWS and len(arms[ARM]) == DRAWS:
            new[q] = {"domain": pool[q]["domain"], "part": pool[q]["part"], "group": "e0, e1" if q in base else "unused pool",
                      "choose": base[q][0] if q in base else arms[CHOOSE][0], "base": reference, "model": arms[ARM]}
    old_draws = p.base_draws()
    old_arms, _ = p.load(old_draws)
    old = {q: {"domain": d["row"]["domain"], "part": d["row"]["part"], "group": "earlier 167", "choose": d[0],
               "base": p.reference_of(d), "model": old_arms[ARM][q]}
           for q, d in old_draws.items() if is_long(d[0])}
    print(f"complete new long questions: {len(new)}; earlier ones: {len(old)} with",
          sorted({len(v['model']) for v in old.values()}), "draws of the model and", sorted({len(v["base"]) for v in old.values()}), "of the base")

    def line(name, chosen):
        if len(chosen) < 5:
            return None
        right = np.array([[100 * p.mean(v[s], "correct") for s in ("base", "model")] for v in chosen])
        tokens = np.array([[p.mean(v[s], "tokens") for s in ("base", "model")] for v in chosen])
        index = np.random.default_rng(0).integers(0, len(chosen), (10000, len(chosen)))
        loss = right[:, 1] - right[:, 0]
        ends = np.percentile(loss[index].mean(1), [2.5, 97.5])
        sums = tokens[index].sum(1)
        saved, saved_ends = 100 * (1 - tokens[:, 1].sum() / tokens[:, 0].sum()), np.percentile(100 * (1 - sums[:, 1] / sums[:, 0]), [2.5, 97.5])
        print(f"  {name:34s} n={len(chosen):3d} right {right[:, 0].mean():5.1f} -> {right[:, 1].mean():5.1f} | "
              f"{loss.mean():+5.1f} [{ends[0]:+5.1f}, {ends[1]:+5.1f}] points | {saved:4.1f} [{saved_ends[0]:4.1f}, {saved_ends[1]:4.1f}] % tokens saved")
        return loss.mean(), ends

    everything = list(new.values())
    print("\nnew questions")
    main_result = line("all", everything)
    for d in DOMAINS:
        line(d, [v for v in everything if v["domain"] == d])
    for g in ("unused pool", "e0, e1"):
        line(g, [v for v in everything if v["group"] == g])
    line("choosing draw 8-16k", [v for v in everything if v["choose"]["thinking_tokens"] < 16000])
    line("choosing draw 16k or more", [v for v in everything if v["choose"]["thinking_tokens"] >= 16000])
    for part in sorted({v["part"] for v in everything}):
        line(part, [v for v in everything if v["part"] == part])
    for k in range(DRAWS):
        line(f"draw {k + 1} of the model", [{**v, "model": [v["model"][k]]} for v in everything])
    print("\nnew and earlier questions together")
    both = everything + list(old.values())
    line("all", both)
    for d in DOMAINS:
        line(d, [v for v in both if v["domain"] == d])
    line("earlier 167 alone", list(old.values()))
    for side in ("base", "model"):
        draws = [d for v in everything for d in v[side]]
        print(f"unfinished replies, {side}: {sum(d['open'] for d in draws)} of {len(draws)} without an end of the thinking, "
              f"{sum(not d['finished'] for d in draws)} cut at the limit")
    if main_result:
        points, (low, high) = main_result
        verdict = ("LOSES ACCURACY: the whole interval is below 0" if high < 0 else
                   "HOLDS: at most 2 points lost, and a loss of 5 or more excluded" if points >= -2 and low > -5 else "OPEN")
        print("\nRULE:", verdict)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("prepare")
    one.add_argument("--round", choices=("long1", "long2"), required=True)
    two = commands.add_parser("report")
    two.add_argument("--unjudged", action="store_true", help="Only to test this script; program verdicts are then wrong")
    arguments = parser.parse_args()
    {"prepare": prepare, "report": report}[arguments.command](arguments)


if __name__ == "__main__":
    main()
