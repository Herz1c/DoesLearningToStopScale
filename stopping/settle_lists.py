"""Which questions: candidate pools, screening rounds, and the final lists. Processor only.

    python stopping/settle_lists.py avoid              # weights, MATH-500 (test of the replication) and AIME, once
    python stopping/settle_lists.py pools train        # candidates from the questions of the earlier studies
    python stopping/settle_lists.py pools test         # new candidates for both test lists
    python stopping/settle_lists.py probe              # base chains for the checks before training
    python stopping/settle_lists.py round test 1       # which candidates to screen next -> <root>/test/round1.jsonl
    python stopping/settle_lists.py final test         # the list, and its SHA-256
    python stopping/settle_lists.py disjoint test      # last check that no question was used before; needed to go on

Lists: rep (50 mathematics questions of intermediate difficulty), train (500 questions with two short chains), test
(240 new questions in three length buckets), test2 (120 more long ones, only for an undecided first look).

Screening goes in rounds: a first part of the candidates, then as many more as the yield so far says are missing.
Candidates of a domain are always taken in their fixed order and the list takes the first that fit, so neither the
size of the rounds nor what finished first has any part in the choice.

Needs: the sources of stopping/long_tasks.py (SOURCES=..., default ~/qwen-scaling/sources_long) and every file of FORBIDDEN
below: the questions trained on, validated on or kept for the benchmarks. One that is missing stops this; a study cannot
claim to be clear of questions it never saw. (If one is lost for good: MISSING_OK="file file". That is written into
<root>/avoid.json and printed with every list, and works only once PREREGISTRATION.md has a line "MISSING_OK <file>".) Every other data/*.jsonl that
is here is avoided too. <root>/avoid.json holds the SHA-256 of each file. "pools" needs no card and may run on another
Linux machine: copy <root>/*/candidates.jsonl and <root>/avoid.json over, and it is not done again.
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
# every set of mathematics, code or choice questions a model of this project was trained, validated or tested on
FORBIDDEN = ("data/long_cal_all.jsonl", "data/long_full_all.jsonl", "data/long_val_all.jsonl", "data/train.jsonl",
             "data/math_hard_train.jsonl", "data/code_train.jsonl", "data/pool4b_math.jsonl", "data/pool4b_code.jsonl",
             "data/pool27b_math.jsonl", "data/pool27b_code.jsonl", "bench/questions.jsonl", "bench_reference/questions.jsonl")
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
    for name, revision in ((c.MODEL, c.MODEL_REVISION), c.CONFSFT):
        if not Path(name).exists():
            snapshot_download(name, revision=revision)
    from stopping.long_tasks import MATH_SUFFIX, user
    paths = {name: hf_hub_download(repo, file, repo_type="dataset", revision=revision)
             for name, (repo, file, revision) in FILES.items()}
    rows = []
    for row in c.read_rows(paths["math500"], whole=True)[:c.PLAN["math500"]]:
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
    from stopping.long_tasks import CHOICE_SUFFIX, CODE_PREFIX, MATH_SUFFIX
    for instruction in (CHOICE_SUFFIX, CODE_PREFIX, MATH_SUFFIX):       # common to all questions of a kind, no overlap
        content = str(content).replace(instruction, "")
    return content


def marks(text):
    """The text's 8-grams; one of fewer than eight words is its own single mark, so that short questions are compared too."""
    import re
    from stopping.long_tasks import grams
    return grams(text) or ({"whole: " + " ".join(re.findall(r"\w+", text.lower()))} if re.search(r"\w", text) else set())


def public():
    return [c.ROOT / "math500.jsonl", c.ROOT / "avoid_aime.jsonl"]


def earlier():
    """Every file of earlier questions, all of FORBIDDEN among them; stops when one of those is missing."""
    allowed = os.environ.get("MISSING_OK", "").split()
    said = Path("PREREGISTRATION.md").read_text(encoding="utf-8") if Path("PREREGISTRATION.md").exists() else ""
    unsaid = [p for p in allowed if f"MISSING_OK {p}" not in said]
    if unsaid and not c.SMOKE:
        raise SystemExit(f"to go on without {', '.join(unsaid)}, PREREGISTRATION.md needs a line \"MISSING_OK <file>\" with the reason for each")
    missing = [p for p in FORBIDDEN if not Path(p).exists() and p not in allowed]
    if missing and not c.SMOKE:
        raise SystemExit(f"earlier questions are missing, so nothing can be shown to be clear of them: {', '.join(missing)} (see the head of this file)")
    paths = sorted({Path(p) for p in FORBIDDEN if Path(p).exists()} | {Path(p) for p in glob.glob("data/*.jsonl")})
    return paths, [p for p in FORBIDDEN if not Path(p).exists()]


def overlap(paths):
    """drop(text): 15% or more of its 8-grams occur in the files - the limit of every earlier pool."""
    seen = set()
    for path in paths:
        for row in c.read_rows(path, whole=True):
            seen |= marks(question_text(row))

    def drop(text):
        own = marks(text)
        return bool(own) and len(own & seen) / len(own) >= 0.15
    return drop


def without_twins(rows):
    """Rows without those that share half of their 8-grams or more with one earlier row: the same problem told twice."""
    owners, kept = collections.defaultdict(list), []
    for row in rows:
        own = marks(question_text(row))
        shared = collections.Counter(k for g in own for k in owners[g])
        if own and shared and shared.most_common(1)[0][1] >= 0.5 * len(own):
            continue
        for g in own:
            owners[g].append(len(kept))
        kept.append(row)
    return kept


def clear_of(first, rows):
    """The rows under the limit of "overlap" against all of the first ones together, whichever of those end up in the list."""
    seen = set().union(*(marks(question_text(r)) for r in first))
    return [r for r in rows if len((own := marks(question_text(r))) & seen) < 0.15 * len(own)]


def disjoint(kind):
    """The final list against every earlier question, the training lists and (test2) the first test list, as the files are
    now: the same questions as when the candidates were drawn, and no overlap. Leaves <root>/disjoint.<kind>.json."""
    note = c.ROOT / "avoid.json"
    if not note.exists():
        raise SystemExit(f"{note} is missing: it comes from \"pools test\" and has to be copied along with the candidates")
    known, (paths, absent) = json.loads(note.read_text()), earlier()
    changed = [p for p, made in known["files"].items() if not Path(p).exists() or c.digest(p) != made["sha256"]]
    if changed:
        raise SystemExit(f"changed or gone since the candidates were drawn: {', '.join(changed)}")
    against = public() + paths + [list_path(k) for k in ("train", "rep") + (("test",) if kind == "test2" else ())]
    drop = overlap(against)
    prompts = {json.dumps(r["prompt"]) for p in against for r in c.read_rows(p, whole=True) if "prompt" in r}
    rows = c.read_rows(list_path(kind))
    bad = [r["id"] for r in rows if json.dumps(r["prompt"]) in prompts or drop(question_text(r))]
    if bad or len({r["id"] for r in rows}) != len(rows):
        raise SystemExit(f"{len(bad)} questions of {kind} were used before or come twice: {bad[:5]}")
    (c.ROOT / f"disjoint.{kind}.json").write_text(json.dumps({"list": c.digest(list_path(kind)), "train": c.digest(list_path("train")),
                                                              "against": {str(p): c.digest(p) for p in against}, "absent": absent}, indent=1))
    print(f"{kind}: {len(rows)} questions, none in the {len(against)} files of earlier questions" + (f"; NOT CHECKED against {', '.join(absent)}" if absent else ""))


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
        for r in c.read_rows(path, whole=True):
            if r["task"] in TASKS:
                yield dict({k: r[k] for k in ("sample", "tokens", "closed", "thinking_tokens", "finished", "token_ids",
                                              "correct", "prompt", "answer", "task")},
                           id=c.question_id(TASKS[r["task"]], r["prompt"]))


def reference_judge(items):
    """The judge that grades the replies, for choosing the programs too: a machine fault never drops a question."""
    from stopping.settle_judge import judge
    return {key: (v["status"] == "PASS", v["status"]) for key, v in judge(items, first_failure=True).items()}


def pools(kind):
    """train: from the questions of the earlier studies; test: new, clear of all of them."""
    for path in USED:
        if not path.exists():
            raise SystemExit(f"{path} is missing: unpack long_cal_pools.tar.gz and long_pools.tar.gz here")
    if (folder(kind) / "candidates.jsonl").exists():
        return print(f"candidates for {kind}: already there")
    if kind == "train":
        drop, rows = overlap(public()), {}
        for path in USED:
            for row in c.read_rows(path, whole=True):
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
    if not Path(sources).is_dir():
        raise SystemExit(f"the sources of the questions are missing: {sources} (see the head of this file)")
    paths, absent = earlier()
    c.ROOT.mkdir(parents=True, exist_ok=True)
    (c.ROOT / "avoid.json").write_text(json.dumps({"files": {p.as_posix(): {"sha256": c.digest(p), "rows": len(c.read_rows(p, whole=True))} for p in paths},
                                                   "absent": absent, "sources": {p.relative_to(sources).as_posix(): p.stat().st_size
                                                                                 for p in sorted(Path(sources).rglob("*")) if p.is_file() and ".cache" not in p.parts}}, indent=1))
    print(f"clear of {len(paths)} files of earlier questions" + (f"; NOT of {', '.join(absent)}, which are missing" if absent else ""))
    drop = overlap(public() + paths)
    old = {json.dumps(r["prompt"]) for p in paths for r in c.read_rows(p, whole=True) if "prompt" in r}
    looks, size = 2, c.PLAN["candidates"]
    count = looks * size
    built = {"math": lt.math_rows(sources, count * 11 // 10, random.Random("settle:math"), drop),
             "code": lt.code_rows(sources, count * 11 // 10, random.Random("settle:code"), drop, reference_judge),
             "choice": lt.choice_rows(sources, count * 5 // 4 + 4, random.Random("settle:choice"), drop, None)}
    order = {1: [], 2: []}
    for domain, rows in built.items():
        rows = [plain(r, domain) for r in rows if json.dumps(r["prompt"]) not in old and not drop(question_text(r))]
        rows = list({r["id"]: r for r in rows}.values())
        random.Random(f"settle:order:{domain}").shuffle(rows)
        rows = without_twins(rows)
        later = clear_of(rows[:size], rows[size:])[:size]           # "disjoint test2" holds them to this limit
        order[1] += rows[:size]
        order[2] += later
        print(f"new {domain}: {len(rows)} candidates, {len(rows[:size])} for the first look and {len(later)} for a second", dict(collections.Counter(r["part"] for r in rows)))
        places = sum(q[domain] for q in c.PLAN["test"].values())
        if len(rows[:size]) < places:
            raise SystemExit(f"only {len(rows)} new {domain} questions for {places} places: look at the sources and the overlap filter")
    for look, kind in ((2, "test2"), (1, "test")):          # "test" last: when it is there, both are
        random.Random(f"settle:mix:{kind}").shuffle(order[look])
        c.write_rows(folder(kind) / "candidates.jsonl", order[look])


def probe():
    """Two questions to see that a foreign model loads, then base chains for the table of natural endings and the choice of the forced form: the calibration replies, or -
    where that folder is missing - the questions of PLAN["probe"], to be answered by stopping/settle_generate.py."""
    c.write_rows(folder("probe") / "load.jsonl", c.read_rows(folder("train") / "candidates.jsonl")[:2])
    replies = list(calibration())
    if replies:
        questions = {r["id"]: {k: r[k] for k in ("id", "prompt", "answer", "task")} | {"most": 0} for r in replies}     # nothing to generate
        c.write_rows(folder("probe") / "calibration.jsonl",
                     [{k: v for k, v in r.items() if k not in ("prompt", "answer", "task", "correct")} for r in replies])
        c.write_rows(folder("probe") / "questions.jsonl", questions.values())
        return print(f"probe: {len(replies)} calibration replies of {len(questions)} questions")
    rows, taken = [], collections.Counter()
    for r in c.read_rows(folder("train") / "candidates.jsonl"):
        if taken[r["domain"]] < c.PLAN["probe"][r["domain"]]:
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
    """The place in the list a fully screened question is good for, or None. "unsolved": long, and wrong both times. The rule
    "at least one right" leaves those out of the verdict; a few are measured beside it (stopping/settle_report.py)."""
    if kind == "train":
        fits = all(r["closed"] and r["finished"] and r["tokens"] < c.PLAN["cap_train"] for r in replies)
        return "short" if fits else None
    bucket = c.bucket_of(mean_thinking(replies))
    return bucket if any(r["correct"] for r in replies) else "unsolved" if bucket == "8-32k" else None


def mean_thinking(replies):
    return sum(r["thinking_tokens"] for r in replies) / len(replies)


def quotas(kind):
    if kind == "train":
        return {"short": {d: c.PLAN["train"][d] for d in c.DOMAINS}}
    want = {b: dict(q) for b, q in c.PLAN[kind].items()}
    if kind == "test":
        want["unsolved"] = {d: c.PLAN["unsolved"] for d in c.DOMAINS}
    return want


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
            accepted.append(dict(r, bucket=place, base_thinking=round(mean_thinking(table[r["id"]]), 1),
                                 **({"most": c.PLAN["unsolved_samples"]} if place == "unsolved" else {})))
    return accepted, want, count, fits


def next_round(kind, candidates, table, last=()):
    """Rows to screen now. First two fifths of the candidates (training: 1.3 times the places), then what the yield
    so far predicts, with 15% on top. For a domain in `last` everything that is left, if it has an empty place.
    Multiple choice is finished two rounds before the others (chains/settle.py): its empty places go to mathematics and
    code, and those need rounds of their own afterwards."""
    if kind == "rep":
        return next_round_rep(candidates, table, last)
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
                if missing > 0 and place != "unsolved":         # those are taken where they turn up, never looked for
                    share = max(got[(place, domain)], 0.5) / count[domain]
                    number = len(mine) if domain in last else max(number, math.ceil(1.15 * missing / share))
        todo = [r for r in mine if len(table.get(r["id"], ())) < rollouts]
        rows += [dict(r, want=[0, rollouts]) for r in todo[:number]]
    return rows


def middle(replies):
    """Right in 25-75% of all 20 replies (a reply that ran into the cap counts as wrong)."""
    rule = c.PLAN["rep"]
    return len(replies) == rule["rollouts"] and rule["low"] <= sum(r["correct"] for r in replies) / len(replies) <= rule["high"]


def next_round_rep(candidates, table, last=()):
    """Six replies first; only questions neither always right nor always wrong get the other fourteen. The last round begins
    no new question: it could not be finished."""
    rule = c.PLAN["rep"]
    first, rest = rule["first"], rule["rollouts"] - rule["first"]
    done = [r for r in candidates if middle(table.get(r["id"], ()))]
    open_ = [r for r in candidates if len(table.get(r["id"], ())) == first
             and (rule["low"] == 0 or 0 < sum(x["correct"] for x in table[r["id"]]) < first)]
    missing = rule["questions"] - len(done)
    if missing <= 0:
        return []
    rows = [dict(r, want=[first, rest]) for r in open_[:math.ceil(2 * missing)]]      # about half of them fit in the end
    if 0.5 * len(open_) < missing and not last:
        fresh = [r for r in candidates if len(table.get(r["id"], ())) < first]
        rows += [dict(r, want=[0, first]) for r in fresh[:rule["round"]]]
    return rows


def run_round(kind, number, last):
    candidates = c.read_rows(folder(kind) / "candidates.jsonl")
    rows = next_round(kind, candidates, screened(kind), last)
    c.write_rows(folder(kind) / f"round{number}.jsonl", rows)
    print(f"{kind}, round {number}: {len(rows)} questions, {sum(r['want'][1] for r in rows)} replies",
          dict(collections.Counter(r["domain"] for r in rows)))


def final(kind):
    candidates, table = c.read_rows(folder(kind) / "candidates.jsonl"), screened(kind)
    if kind == "rep":
        rows = [dict(r, right=sum(x["correct"] for x in table[r["id"]])) for r in candidates if middle(table.get(r["id"], ()))]
        rows = rows[:c.PLAN["rep"]["questions"]]
        if len(rows) < c.PLAN["rep"]["questions"]:
            raise SystemExit(f"only {len(rows)} questions of intermediate difficulty after the last round, {c.PLAN['rep']['questions']} are registered: "
                             "the replication cannot be run on these candidates")
    else:
        rows, want, count, fits = fill(kind, candidates, table)
        got = collections.Counter((r["bucket"], r["domain"]) for r in rows)
        print(f"{'':8}" + "".join(f"{d:>18}" for d in c.DOMAINS))
        for place, wanted in want.items():
            print(f"{place:8}" + "".join(f"{got[(place, d)]:>9} of {wanted[d]:<5}" for d in c.DOMAINS))
        print("screened:", dict(count))
        if kind == "train" and len(rows) < sum(want["short"].values()) and not c.SMOKE:
            raise SystemExit("too few training questions: every candidate was screened, and the registered 250 + 125 + 125 cannot be filled")
        left = [d for d in c.DOMAINS if count[d] < sum(r["domain"] == d for r in candidates)]
        empty = {f"{place} {d}": [got[(place, d)], wanted[d]] for place, wanted in want.items() if place != "unsolved"
                 for d in c.DOMAINS if got[(place, d)] < wanted[d]}
        if any(name.split()[-1] in left for name in empty) and not c.SMOKE:
            raise SystemExit(f"places are empty ({empty}) although not every candidate of {', '.join(left)} was screened: the last round is missing")
        for name, (have, wanted) in empty.items():
            print(f"NOT FILLED: {name}, {have} of the registered {wanted}; every candidate was screened")
        (c.ROOT / "lists").mkdir(parents=True, exist_ok=True)
        (c.ROOT / "lists" / f"{kind}.empty.json").write_text(json.dumps(empty, indent=1))
        long = sum(r["bucket"] == "8-32k" for r in rows)
        if kind == "test" and long < c.PLAN["min_long"]:
            raise c.Ends(f"only {long} long questions, fewer than {c.PLAN['min_long']}: as registered, the study stops here")
        if kind == "test2" and long < c.PLAN["min_second"]:
            why = (f"only {long} new long questions, fewer than {c.PLAN['min_second']}: as registered, there is no second look and the "
                   "first one, UNDECIDED, is final")
            (c.ROOT / "second_look.json").write_text(json.dumps({"verdict": "UNDECIDED", "final": True, "why": why}))
            (c.ROOT / "second_look.md").write_text(f"# Final: UNDECIDED\n\nThere was no second look: {why}. The numbers are in first_look.md.\n", encoding="utf-8")
            raise c.Ends(why)
        if kind != "train":             # how common each kind of long question is among all that were screened for this look
            (c.ROOT / "lists" / f"{kind}.shares.json").write_text(json.dumps(
                {d: {"solved": fits[("8-32k", d)], "unsolved": fits[("unsolved", d)], "screened": count[d]} for d in c.DOMAINS}, indent=1))
    c.write_rows(list_path(kind), rows)
    print(f"{list_path(kind)}: {len(rows)} questions\nSHA-256 {c.digest(list_path(kind))}")


def join():
    """Both test lists in one file, for grading what was made on both."""
    c.write_rows(list_path("both"), c.read_rows(list_path("test")) + c.read_rows(list_path("test2")))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("avoid", "pools", "probe", "round", "final", "disjoint", "join"))
    parser.add_argument("kind", nargs="?", choices=("rep", "train", "test", "test2"))
    parser.add_argument("number", nargs="?", type=int)
    parser.add_argument("--last", nargs="*", choices=c.DOMAINS, help="round: no round comes after this one for these domains (none named: for all)")
    a = parser.parse_args()
    if a.what == "round":
        run_round(a.kind, a.number, () if a.last is None else a.last or c.DOMAINS)
    elif a.what == "final":
        final(a.kind)
    elif a.what == "disjoint":
        disjoint(a.kind)
    elif a.what == "pools":
        pools(a.kind)
    else:
        {"avoid": avoid, "probe": probe, "join": join}[a.what]()


if __name__ == "__main__":
    main()
