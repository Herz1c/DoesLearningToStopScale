"""Which questions: candidate pools, screening rounds, and the final lists. Processor only.

    python stopping/settle_lists.py avoid              # weights, MATH-500 (test of the replication) and AIME, once
    python stopping/settle_lists.py pools train        # candidates from the questions of the earlier studies
    python stopping/settle_lists.py pools test         # new candidates for both test lists
    python stopping/settle_lists.py probe              # base chains for the checks before training
    python stopping/settle_lists.py round test 1       # which candidates to screen next -> <root>/test/round1.jsonl
    python stopping/settle_lists.py final test         # the list, and its SHA-256

Lists: rep (50 mathematics questions of intermediate difficulty), train (500 questions with two short chains), test
(240 new questions in three length buckets), test2 (120 more long ones, only for an undecided first look).

Screening goes in rounds: a first part of the candidates, then as many more as the yield so far says are missing.
Candidates of a domain are always taken in their fixed order and the list takes the first that fit, so neither the
size of the rounds nor what finished first has any part in the choice.

Needs: data/long_cal_all.jsonl and data/long_full_all.jsonl (training side); for the new test questions the sources of
stopping/long_tasks.py (SOURCES=..., default ~/qwen-scaling/sources_long) and the reference and short benchmarks'
questions.jsonl (AVOID="file file", default bench/questions.jsonl bench_reference/questions.jsonl). "pools" needs no
card and may run on another Linux machine: copy <root>/*/candidates.jsonl over and it is not done again.
"""

import argparse
import collections
import csv
import glob
import json
import math
import os
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stopping import settle_common as c  # noqa: E402

TASKS = {"math_boxed": "math", "code_io": "code", "multiple_choice": "choice"}
CALIBRATION = Path(os.environ.get("CAL", "runs/4b_long_cal"))
USED = [Path("data/long_cal_all.jsonl"), Path("data/long_full_all.jsonl")]
FILES = {"math500": ("HuggingFaceH4/MATH-500", "test.jsonl", "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"),
         "aime": ("di-zhang-fdu/AIME_1983_2024", "AIME_Dataset_1983_2024.csv", "3e2cc86390666c5c756622afc0eeb9e6194496bc")}


def folder(kind):
    return c.ROOT / kind


def list_path(kind):
    return c.ROOT / "lists" / f"{kind}.jsonl"


# ---- overlap -------------------------------------------------------------------------------------------------

def avoid():
    """The two public files, and the weights, so that no card waits for a download."""
    from huggingface_hub import hf_hub_download, snapshot_download
    for name, revision in ((c.MODEL, None), c.CONFSFT):
        if not Path(name).exists():
            snapshot_download(name, revision=revision)
    from stopping.long_tasks import MATH_SUFFIX, user
    paths = {name: hf_hub_download(repo, file, repo_type="dataset", revision=revision)
             for name, (repo, file, revision) in FILES.items()}
    rows = []
    for row in c.read_rows(paths["math500"])[:c.PLAN["math500"]]:
        prompt = user(row["problem"].strip() + MATH_SUFFIX)
        rows.append({"id": c.question_id("math500", prompt), "prompt": prompt, "answer": str(row["answer"]),
                     "task": "math_boxed", "domain": "math", "source": "math500"})
    with open(paths["aime"], encoding="utf-8", newline="") as stream:
        aime = [{"question": r["Question"]} for r in csv.DictReader(stream) if 2000 <= int(r["Year"]) <= 2023]
    if len(aime) < 600:
        raise SystemExit(f"only {len(aime)} AIME problems of 2000-2023 in the file: wrong file or columns")
    c.write_rows(c.ROOT / "avoid_aime.jsonl", aime)
    c.write_rows(c.ROOT / "math500.jsonl", rows)
    print(f"MATH-500: {len(rows)} questions; AIME 2000-2023: {len(aime)} (only to stay clear of)")


def question_text(row):
    content = row.get("messages") or row.get("prompt") or row.get("question") or ""
    if isinstance(content, list):
        content = " ".join(str(m.get("content") or "") for m in content)
    from stopping.long_tasks import MATH_SUFFIX
    return str(content).replace(MATH_SUFFIX, "")        # the common instruction is no overlap


def overlap(paths):
    """drop(text): 15% or more of its 8-grams occur in the files - the limit of every earlier pool."""
    from stopping.long_tasks import grams
    seen = set()
    for path in paths:
        for row in c.read_rows(path):
            seen |= grams(question_text(row))

    def drop(text):
        own = grams(text)
        return bool(own) and len(own & seen) / len(own) >= 0.15
    return drop


# ---- candidates ----------------------------------------------------------------------------------------------

def plain(row, domain):
    keep = {k: row[k] for k in ("prompt", "answer", "task", "source", "part", "tests", "name", "rating") if k in row}
    return {"id": c.question_id(domain, row["prompt"]), "domain": domain, **keep}


def prior():
    """question id -> how many of the two calibration replies were right within Settle's 8,192 tokens."""
    table = collections.Counter()
    for r in calibration():
        table[r["id"]] += bool(r["correct"]) and r["finished"] and r["tokens"] < c.PLAN["cap_train"]
    return table


def calibration():
    """The base model's earlier calibration replies in this study's form (none when the folder is not there)."""
    for path in sorted(CALIBRATION.glob("rollouts*.jsonl")):
        for r in c.read_rows(path):
            if r["task"] in TASKS:
                yield dict({k: r[k] for k in ("sample", "tokens", "closed", "thinking_tokens", "finished", "token_ids",
                                              "correct", "prompt", "answer", "task")},
                           id=c.question_id(TASKS[r["task"]], r["prompt"]))


def pools(kind):
    """train: from the questions of the earlier studies; test: new, clear of all of them."""
    for path in USED:
        if not path.exists():
            raise SystemExit(f"{path} is missing: unpack long_cal_pools.tar.gz and long_pools.tar.gz here")
    public = [c.ROOT / "math500.jsonl", c.ROOT / "avoid_aime.jsonl"]
    if (folder(kind) / "candidates.jsonl").exists():
        return print(f"candidates for {kind}: already there")
    if kind == "train":
        drop, rows = overlap(public), {}
        for path in USED:
            for row in c.read_rows(path):
                if row["task"] in TASKS and not drop(question_text(row)):
                    row = plain(row, TASKS[row["task"]])
                    rows[row["id"]] = row
        rows = [rows[k] for k in sorted(rows)]
        random.Random("settle:train").shuffle(rows)
        c.write_rows(folder("train") / "candidates.jsonl", rows)
        # Settle's 50 questions are right in 25-75% of the replies. Where the calibration already has two replies, those
        # right once come first: it only saves card time, the rule itself is applied to 20 new replies.
        seen = prior()
        middle = {1: 0, 2: 1, 0: 2}
        questions = sorted((r for r in rows if r["domain"] == "math"),
                           key=lambda r: middle[seen[r["id"]]] if r["id"] in seen else 1)
        c.write_rows(folder("rep") / "candidates.jsonl", questions)
        print("candidates for training:", dict(collections.Counter(r["domain"] for r in rows)), f"({len(seen)} with calibration replies)")
        return
    from stopping import long_tasks as lt
    sources = os.environ.get("SOURCES", os.path.expanduser("~/qwen-scaling/sources_long"))
    benchmarks = [Path(p) for p in os.environ.get("AVOID", "bench/questions.jsonl bench_reference/questions.jsonl").split()]
    missing = [str(p) for p in benchmarks if not p.exists()] + ([] if Path(sources).is_dir() else [sources])
    if missing:
        raise SystemExit(f"missing for the overlap filter or as a source: {missing} (see the head of this file)")
    earlier = [Path(p) for p in sorted(glob.glob("data/*.jsonl"))]
    drop = overlap(public + benchmarks + earlier)
    old = {json.dumps(r["prompt"]) for p in earlier for r in c.read_rows(p) if "prompt" in r}
    looks, size = 2, c.PLAN["candidates"]
    count = looks * size
    built = {"math": lt.math_rows(sources, count * 11 // 10, random.Random("settle:math"), drop),
             "code": lt.code_rows(sources, count * 11 // 10, random.Random("settle:code"), drop),
             "choice": lt.choice_rows(sources, count * 5 // 4 + 4, random.Random("settle:choice"), drop, None)}
    order = {1: [], 2: []}
    for domain, rows in built.items():
        rows = [plain(r, domain) for r in rows if json.dumps(r["prompt"]) not in old]
        rows = list({r["id"]: r for r in rows}.values())
        random.Random(f"settle:order:{domain}").shuffle(rows)
        order[1] += rows[:size]
        order[2] += rows[size:count]
        print(f"new {domain}: {len(rows)} candidates (wanted {count})", dict(collections.Counter(r["part"] for r in rows)))
    for look, kind in ((1, "test"), (2, "test2")):
        random.Random(f"settle:mix:{kind}").shuffle(order[look])
        c.write_rows(folder(kind) / "candidates.jsonl", order[look])


def probe():
    """Base chains for the table of natural endings and the choice of the forced form: the calibration replies, or -
    where that folder is missing - 60 questions a domain, to be answered by stopping/settle_generate.py."""
    replies = list(calibration())
    if replies:
        questions = {r["id"]: {k: r[k] for k in ("id", "prompt", "answer", "task")} for r in replies}
        c.write_rows(folder("probe") / "replies.jsonl",
                     [{k: v for k, v in r.items() if k not in ("prompt", "answer", "task", "correct")} for r in replies])
        c.write_rows(folder("probe") / "questions.jsonl", questions.values())
        return print(f"probe: {len(replies)} calibration replies of {len(questions)} questions")
    rows, taken = [], collections.Counter()
    for r in c.read_rows(folder("train") / "candidates.jsonl"):
        if taken[r["domain"]] < (6 if c.SMOKE else 60):
            taken[r["domain"]] += 1
            rows.append(r)
    c.write_rows(folder("probe") / "questions.jsonl", rows)
    print(f"probe: no calibration replies in {CALIBRATION}; {len(rows)} questions to answer")


# ---- screening -----------------------------------------------------------------------------------------------

def screened(kind):
    """question id -> its screening replies (small rows). Training needs no grades, only lengths."""
    path = folder(kind) / ("replies.jsonl" if kind == "train" else "replies.grades.jsonl")
    table = collections.defaultdict(list)
    for r in c.keyed(c.read_rows(path), path).values():
        r.pop("token_ids", None)
        table[r["id"]].append(r)
    return table


def cell(kind, replies):
    """The place in the list a fully screened question is good for, or None."""
    if kind == "train":
        fits = all(r["closed"] and r["finished"] and r["tokens"] < c.PLAN["cap_train"] for r in replies)
        return "short" if fits else None
    return c.bucket_of(mean_thinking(replies)) if any(r["correct"] for r in replies) else None


def mean_thinking(replies):
    return sum(r["thinking_tokens"] for r in replies) / len(replies)


def quotas(kind):
    if kind == "train":
        return {"short": {d: c.PLAN["train"][d] for d in c.DOMAINS}}
    return {b: dict(q) for b, q in c.PLAN[kind].items()}


def fill(kind, candidates, table):
    """(accepted rows in order, wanted per cell and domain, screened count per domain, yield counts)."""
    full = c.PLAN["train"]["rollouts"] if kind == "train" else 2
    want, count, fits = quotas(kind), collections.Counter(), collections.Counter()
    per_domain = collections.Counter(r["domain"] for r in candidates)
    places = {}
    for r in candidates:
        if len(table.get(r["id"], ())) == full:
            count[r["domain"]] += 1
            places[r["id"]] = cell(kind, table[r["id"]])
            fits[(places[r["id"]], r["domain"])] += 1
    if kind != "train" and count["choice"] == per_domain["choice"]:     # registered: empty long choice places are split
        empty = max(0, want["8-32k"]["choice"] - fits[("8-32k", "choice")])
        want["8-32k"]["choice"] -= empty
        want["8-32k"]["math"] += empty - empty // 2
        want["8-32k"]["code"] += empty // 2
    taken, accepted = collections.Counter(), []
    for r in candidates:
        place = places.get(r["id"])
        if place in want and taken[(place, r["domain"])] < want[place][r["domain"]]:
            taken[(place, r["domain"])] += 1
            accepted.append(dict(r, bucket=place, base_thinking=round(mean_thinking(table[r["id"]]), 1)))
    return accepted, want, count, fits


def next_round(kind, candidates, table):
    """Rows to screen now. First two fifths of the candidates (training: 1.3 times the places), then what the yield
    so far predicts, with 15% on top."""
    if kind == "rep":
        return next_round_rep(candidates, table)
    accepted, want, count, _ = fill(kind, candidates, table)
    got = collections.Counter((r["bucket"], r["domain"]) for r in accepted)
    rollouts, rows = (c.PLAN["train"]["rollouts"] if kind == "train" else 2), []
    for domain in c.DOMAINS:
        mine = [r for r in candidates if r["domain"] == domain]
        if not count[domain]:
            number = math.ceil(1.3 * want["short"][domain]) if kind == "train" else math.ceil(0.4 * len(mine))
        else:
            number = 0
            for place, wanted in want.items():
                missing = wanted[domain] - got[(place, domain)]
                if missing > 0:
                    share = max(got[(place, domain)], 0.5) / count[domain]
                    number = max(number, math.ceil(1.15 * missing / share))
        todo = [r for r in mine if len(table.get(r["id"], ())) < rollouts]
        rows += [dict(r, want=[0, rollouts]) for r in todo[:number]]
    return rows


def middle(replies):
    """Right in 25-75% of all 20 replies (a reply that ran into the cap counts as wrong)."""
    rule = c.PLAN["rep"]
    return len(replies) == rule["rollouts"] and rule["low"] <= sum(r["correct"] for r in replies) / len(replies) <= rule["high"]


def next_round_rep(candidates, table):
    """Six replies first; only questions neither always right nor always wrong get the other fourteen."""
    rule = c.PLAN["rep"]
    first, rest = rule["first"], rule["rollouts"] - rule["first"]
    done = [r for r in candidates if middle(table.get(r["id"], ()))]
    open_ = [r for r in candidates if len(table.get(r["id"], ())) == first
             and (rule["low"] == 0 or 0 < sum(x["correct"] for x in table[r["id"]]) < first)]
    missing = rule["questions"] - len(done)
    if missing <= 0:
        return []
    rows = [dict(r, want=[first, rest]) for r in open_[:math.ceil(2 * missing)]]      # about half of them fit in the end
    if 0.5 * len(open_) < missing:
        fresh = [r for r in candidates if len(table.get(r["id"], ())) < first]
        rows += [dict(r, want=[0, first]) for r in fresh[:rule["round"]]]
    return rows


def run_round(kind, number):
    candidates = c.read_rows(folder(kind) / "candidates.jsonl")
    rows = next_round(kind, candidates, screened(kind))
    c.write_rows(folder(kind) / f"round{number}.jsonl", rows)
    print(f"{kind}, round {number}: {len(rows)} questions, {sum(r['want'][1] for r in rows)} replies",
          dict(collections.Counter(r["domain"] for r in rows)))


def final(kind):
    candidates, table = c.read_rows(folder(kind) / "candidates.jsonl"), screened(kind)
    if kind == "rep":
        rows = [dict(r, right=sum(x["correct"] for x in table[r["id"]])) for r in candidates if middle(table.get(r["id"], ()))]
        rows = rows[:c.PLAN["rep"]["questions"]]
        if len(rows) < c.PLAN["rep"]["questions"]:
            raise SystemExit(f"only {len(rows)} questions of intermediate difficulty: add a round (settle_lists.py round rep ...)")
    else:
        rows, want, count, fits = fill(kind, candidates, table)
        got = collections.Counter((r["bucket"], r["domain"]) for r in rows)
        print(f"{'':8}" + "".join(f"{d:>18}" for d in c.DOMAINS))
        for place, wanted in want.items():
            print(f"{place:8}" + "".join(f"{got[(place, d)]:>9} of {wanted[d]:<5}" for d in c.DOMAINS))
        print("screened:", dict(count))
        if kind == "train" and len(rows) < sum(want["short"].values()) and not c.SMOKE:
            raise SystemExit("too few training questions: add a round")
        long = sum(r["bucket"] == "8-32k" for r in rows)
        if kind == "test" and long < c.PLAN["min_long"]:
            raise SystemExit(f"only {long} long questions, fewer than {c.PLAN['min_long']}: as registered, the study stops here")
    c.write_rows(list_path(kind), rows)
    print(f"{list_path(kind)}: {len(rows)} questions\nSHA-256 {c.digest(list_path(kind))}")


def join():
    """Both test lists in one file, for grading what was made on both."""
    c.write_rows(list_path("both"), c.read_rows(list_path("test")) + c.read_rows(list_path("test2")))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("avoid", "pools", "probe", "round", "final", "join"))
    parser.add_argument("kind", nargs="?", choices=("rep", "train", "test", "test2"))
    parser.add_argument("number", nargs="?", type=int)
    a = parser.parse_args()
    if a.what == "round":
        run_round(a.kind, a.number)
    elif a.what == "final":
        final(a.kind)
    elif a.what == "pools":
        pools(a.kind)
    else:
        {"avoid": avoid, "probe": probe, "join": join}[a.what]()


if __name__ == "__main__":
    main()
