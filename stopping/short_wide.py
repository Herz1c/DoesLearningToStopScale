"""The wider round on the 4B: four kinds of questions, long ones among them, and a second step of shortening (SHORT_CHAINS.md, "Added on 2027-01-02, second part")

    python stopping/short_wide.py sources                     # two open question sources; needs a network
    python stopping/short_wide.py draw                        # <root>/pool/wide.train.jsonl and wide.test.jsonl
    python stopping/short_wide.py check                       # GPU: two updates at the longest training length
    python stopping/short_wide.py replies ...                 # GPU: short_generate.py with this round's limit or with the chosen arm
    python stopping/short_wide.py grade --data ... --replies ...
    python stopping/short_wide.py bank --round 1              # the training replies of arm W; --round 2: those of W2
    python stopping/short_wide.py train --round 1 --seed 0 --out checkpoints/short/W        # GPU
    python stopping/short_wide.py report                      # <root>/wide.md and wide.json: which arm goes on
    python stopping/short_wide.py meet                        # <root>/meet.md and meet.json: that arm on ThinkingCap's public sets

W learns the shortest right of 8 replies that the BASE wrote under the request for brevity, W2 the shortest right of 8 that W wrote under it. Both start
from the base, on the same questions, with the same training. So W2 - W is the second step alone.
"""

import argparse
import collections
import json
import os
from pathlib import Path
import random
import re
import statistics
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stopping import short_common as s  # noqa: E402
from evaluation import chat  # noqa: E402
from stopping import settle_common as c, settle_grade, settle_lists as lists, short_again as again, short_pools, short_public as public, short_report as first  # noqa: E402

KINDS = ("math", "programs", "instructions", "knowledge")
DOMAIN = {"math": "math", "programs": "code", "instructions": "choice", "knowledge": "choice"}      # only lets the row through short_generate.py
TRAIN, TEST = (3, 2) if c.SMOKE else (130, 80)              # questions of each kind
BRIEF, NEED = (2, 1) if c.SMOKE else (8, 2)                 # brief replies a question; so many of them have to be right
LIMIT = 2400 if c.SMOKE else 49_152                         # tokens of a brief reply, and so the longest a training reply can be
MIN_TARGETS = 1 if c.SMOKE else 40                          # of every kind
UPDATES, EACH = (3, 1) if c.SMOKE else (240, 2)             # an update takes so many questions of every kind
BAND, JUDGED, SAMPLES = (1, 2, 2) if c.SMOKE else (2, 4, 4)     # replies of the base that give a question its length; those compared; an arm's replies
FOLDER, MEET, POOL = s.ROOT / "wide", s.ROOT / "meet", s.ROOT / "pool"
SOURCES = {"dolly": ("databricks/databricks-dolly-15k", "databricks-dolly-15k.jsonl", "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a"),      # CC BY-SA 3.0
           "supergpqa": ("m-a-p/SuperGPQA", "SuperGPQA-all.jsonl", "4430d4458112c7d4497fdcf94d7cc223313d6acf")}                         # ODC-BY
SHARES = {"Science": 4, "Engineering": 3, "Medicine": 2, **dict.fromkeys(("Agronomy", "Economics", "Education", "History", "Law", "Literature and Arts", "Management", "Military Science", "Philosophy", "Sociology"), 1)}
ARMS = {"E": again.merged(0), "W": s.CKPT / "W" / "merged", "W2": s.CKPT / "W2" / "merged"}


# ---- instructions a program can check --------------------------------------------------------------------------------
# None of them is one of IFBench's 58. Those of HELD are never trained on: the test asks whether the shortness carries over to new ones.

TEXT = {
    "no_digits": "Do not use any digits; write every number out in words.",
    "table": "Present your answer as a Markdown table.",
    "end_question": "End your reply with a question for the reader.",
    "lines": "Your reply must have exactly {n} lines, and every line must have exactly {m} words.",
    "labelled": "Your reply must have exactly {n} lines, each of the form \"Label: text\".",
    "counted": "Write exactly {n} paragraphs. End every paragraph with the number of words in it in round brackets, like (34); the number itself is not counted.",
    "longest_word": "Do not use any word with more than {n} letters.",
    "longest_sentence": "No sentence may have more than {n} words, and there must be at least three sentences.",
    "different_starts": "Write at least four sentences, and begin every one of them with a different word.",
    "total_line": "Write at least three sentences. After them, add one last line that says how many sentences are above it, in the form \"Sentences: 5\".",
    "same_paragraphs": "Write exactly {n} paragraphs with the same number of sentences in each, at least two.",
    "alternate": "Write at least four lines, and put every second line (the second, the fourth and so on) entirely in capital letters, but none of the others.",
    "letter_start": "Do not use any word that begins with the letter \"{n}\".",
    "one_comma": "Write at least three sentences, each with exactly one comma.",
}
NUMBERS = {"lines": {"n": (4, 5, 6), "m": (6, 7, 8, 9)}, "labelled": {"n": (4, 5, 6, 7)}, "counted": {"n": (2, 3)}, "longest_word": {"n": (7, 8, 9)}, "longest_sentence": {"n": (8, 10, 12)},
           "same_paragraphs": {"n": (2, 3, 4)}, "letter_start": {"n": tuple("abcdmpt")}}
TAUGHT = [(k,) for k in ("no_digits", "table", "end_question", "lines", "labelled", "counted", "longest_word", "longest_sentence", "different_starts")] + [
    ("table", "no_digits"), ("table", "longest_word"), ("lines", "no_digits"), ("lines", "longest_word"), ("labelled", "no_digits"), ("labelled", "longest_word"), ("counted", "longest_word"),
    ("counted", "longest_sentence"), ("longest_sentence", "no_digits"), ("longest_sentence", "end_question"), ("different_starts", "no_digits"), ("different_starts", "end_question"), ("longest_word", "end_question")]
HELD = [(k,) for k in ("total_line", "same_paragraphs", "alternate", "letter_start", "one_comma")] + [
    ("total_line", "letter_start"), ("same_paragraphs", "letter_start"), ("same_paragraphs", "one_comma"), ("alternate", "letter_start"), ("letter_start", "one_comma")]


def words(text):
    return [w for w in text.split() if any(x.isalnum() for x in w)]


def sentences(text):
    return [x for x in re.split(r"(?:(?<=[.!?])|(?<=[.!?][\"')\]*_]))\s+|\n+", text) if words(x)]


def lines_of(text):
    return [x.strip() for x in text.splitlines() if words(x)]


def paragraphs(text):
    return [x.strip() for x in re.split(r"\n\s*\n", text.strip()) if words(x)]


def start(text):
    return re.sub(r"^\W+|\W+$", "", words(text)[0]).casefold()


def follows_one(rule, text):
    kind, n = rule["kind"], rule.get("n")
    if kind in ("no_digits", "table", "end_question"):
        from stopping.constraint_tasks import check as old
        return old({"kind": kind}, text)
    if kind == "lines":
        return len(lines_of(text)) == n and all(len(words(x)) == rule["m"] for x in lines_of(text))
    if kind == "labelled":
        return len(lines_of(text)) == n and all(re.match(r"[^:]{1,60}:[*_]*\s+\S", x) for x in lines_of(text))
    if kind == "counted":
        found = [(x, re.search(r"\((\d+)\)[*_.]*$", x)) for x in paragraphs(text)]
        return len(found) == n and all(m and len(words(x[:m.start()])) == int(m[1]) for x, m in found)
    if kind == "longest_word":
        return all(len(x) <= n for x in re.findall(r"[^\W\d_]+", text))
    if kind == "longest_sentence":
        return len(sentences(text)) >= 3 and all(len(words(x)) <= n for x in sentences(text))
    if kind == "different_starts":
        found = [start(x) for x in sentences(text)]
        return len(found) >= 4 and len(set(found)) == len(found)
    if kind == "total_line":
        *above, last = lines_of(text) or [""]
        said = re.fullmatch(r"[*_]*Sentences:[*_]*\s*(\d+)[*_.]*", last)
        return bool(said) and int(said[1]) == len(sentences("\n".join(above))) >= 3
    if kind == "same_paragraphs":
        found = [len(sentences(x)) for x in paragraphs(text)]
        return len(found) == n and len(set(found)) == 1 and found[0] >= 2
    if kind == "alternate":
        return len(lines_of(text)) >= 4 and all(x.isupper() == bool(k % 2) for k, x in enumerate(lines_of(text)))
    if kind == "letter_start":
        return not any(start(w).startswith(n) for w in words(re.sub(r"[-/\u2013\u2014]", " ", text)))
    if kind == "one_comma":
        return len(sentences(text)) >= 3 and all(x.count(",") == 1 for x in sentences(text))
    raise ValueError(kind)


def follows(rules, text):
    """All of them, in a reply of twenty words or more: the shortest right reply is learned, and an empty one must not be it."""
    return len(words(text)) >= 20 and all(follows_one(r, text) for r in rules)


def instructed(tasks, sets, count, rng):
    from stopping.long_tasks import user
    made = []
    for k, task in enumerate(tasks[:count]):
        rules = [{"kind": kind, **{name: rng.choice(values) for name, values in NUMBERS.get(kind, {}).items()}} for kind in sets[k % len(sets)]]
        asked = " ".join(TEXT[r["kind"]].format(**{x: v for x, v in r.items() if x != "kind"}) for r in rules)
        made.append({"prompt": user(f"{task}\n\n{asked}"), "answer": rules, "task": "instruction", "source": "dolly", "part": "+".join(sets[k % len(sets)]), "told": task})
    return made


# ---- questions -------------------------------------------------------------------------------------------------------

def sources():
    from huggingface_hub import hf_hub_download
    for name, (repo, file, revision) in SOURCES.items():
        rows = c.read_rows(hf_hub_download(repo, file, repo_type="dataset", revision=revision), whole=True)
        if name == "dolly":
            rows = [{"text": r["instruction"].strip()} for r in rows if r["category"] in ("open_qa", "general_qa", "brainstorming", "creative_writing") and not r["context"].strip()
                    and 25 <= len(r["instruction"].strip()) <= 400]
        else:
            rows = [{k: r[k] for k in ("question", "options", "answer_letter", "discipline", "field")} for r in rows if r["difficulty"] in ("easy", "middle") and len(r["options"]) >= 8 and len(r["question"]) <= 2500]
        if len(rows) < 5000:
            raise SystemExit(f"{repo}: only {len(rows)} usable rows, this is another file")
        c.write_rows(FOLDER / f"{name}.jsonl", rows)
        print(f"{name}: {len(rows)} usable questions")


def knowledge(rows, count, rng):
    """In turns by discipline, science and engineering more often, as in MMLU-Pro."""
    from stopping.long_tasks import CHOICE_SUFFIX, user
    by, made = collections.defaultdict(list), []
    for r in rng.sample(rows, len(rows)):
        by[r["discipline"]].append(r)
    while len(made) < count and any(by[d] for d in SHARES):
        for d in [d for d, n in SHARES.items() for _ in range(n)]:
            if by[d]:
                r = by[d].pop()
                options = "\n".join(f"{chr(65 + k)}. {text}" for k, text in enumerate(r["options"]))
                made.append({"prompt": user(f"{r['question'].strip()}\n\n{options}{CHOICE_SUFFIX}"), "answer": r["answer_letter"], "task": "options", "source": "supergpqa", "part": d, "told": r["question"]})
    return made[:count]


def split(kind, candidates, drop, old, seen):
    """candidates: {"test": rows, "train": rows}, the same rows where both may come from one list. -> the two lists of a kind. Test first; nothing used before, told twice,
    or close to a question of `seen` or of the other list. Questions are compared by what they ask, not by the sentences all of a kind share."""
    found, before = {}, list(seen)
    for part, size in (("test", TEST), ("train", TRAIN)):
        rows = [{**lists.plain(r, DOMAIN[kind]), "kind": kind, "told": r.get("told") or lists.question_text(r)} for r in candidates[part]]
        rows = sorted({r["id"]: r for r in rows if r["id"] not in old and not drop(r["told"])}.values(), key=lambda r: r["id"])
        random.Random(f"wide:order:{kind}:{part}").shuffle(rows)
        shadows = lists.without_twins([{"prompt": r["told"], "row": r} for r in rows])
        shadows = (lists.clear_of(before, shadows) if before else shadows)[:size]
        found[part] = [{k: v for k, v in x["row"].items() if k != "told"} for x in shadows]
        before += shadows
        print(f"{kind}, {part}: {len(shadows)} of {size}", dict(collections.Counter(r["part"] for r in found[part]).most_common(8)))
        if len(shadows) < 0.8 * size:
            raise SystemExit(f"too few new questions: {kind}, {part}")
    return found, before


def draw():
    if (POOL / "wide.train.jsonl").exists():
        return print("already there")
    from stopping import long_tasks as lt
    where = os.environ.get("SOURCES", "")
    if not where or not Path(where).is_dir():
        raise SystemExit(f"the sources of the questions are missing: SOURCES={where}")
    paths, absent = lists.earlier()
    mine = [POOL / f"{n}.jsonl" for n in ("dev", "train", "again")]
    against = lists.public() + paths + short_pools.candidates_of_settle() + mine + [public.pool(n) for n in public.LISTS]
    gone = [str(p) for p in against if not p.exists()]
    if gone:
        raise SystemExit(f"missing, so nothing can be shown to be clear of them: {', '.join(gone)}")
    drop, both = lists.overlap(against), TRAIN + TEST
    rng = lambda what: random.Random(f"wide:{what}")  # noqa: E731
    tasks = [r["text"] for r in c.read_rows(FOLDER / "dolly.jsonl") if not drop(r["text"])]
    rng("tasks").shuffle(tasks)
    half = 2 * TEST + 10
    built = {"math": lt.math_rows(where, both * 3 // 2 + 12, rng("math"), drop), "programs": lt.code_rows(where, both * 3 // 2 + 10, rng("code"), drop, lists.reference_judge),
             "knowledge": knowledge(c.read_rows(FOLDER / "supergpqa.jsonl"), both * 2 + 20, rng("knowledge"))}
    built = {kind: {"test": rows, "train": rows} for kind, rows in built.items()}
    built["instructions"] = {"test": instructed(tasks, HELD, half, rng("held")), "train": instructed(tasks[half:], TAUGHT, 2 * TRAIN + 10, rng("taught"))}
    old, made, seen = {r["id"] for p in mine for r in c.read_rows(p)}, {"test": [], "train": []}, []
    for kind in KINDS:
        found, seen = split(kind, built[kind], drop, old, seen)
        for part in made:
            made[part] += found[part]
    c.write_rows(POOL / "wide.against.jsonl", [{"file": str(p), "sha256": c.digest(p)} for p in against] + [{"absent": absent}])
    for part in ("test", "train"):          # "train" last: when it is there, both are
        rng(f"mix:{part}").shuffle(made[part])
        c.write_rows(POOL / f"wide.{part}.jsonl", made[part])
    print(f"{len(made['train'])} training and {len(made['test'])} test questions, clear of {len(against)} files" + (f"; NOT of {absent}" if absent else ""))


# ---- replies and grades ------------------------------------------------------------------------------------------------

def chosen(seed):
    """The model that goes to the public sets: the arm wide.json names."""
    arm = json.loads((s.ROOT / "wide.json").read_text())["goes_on"]
    if arm not in ("W", "W2"):
        raise SystemExit("wide.json lets no arm go on: as written down, there is no second meeting with the public sets")
    return arm, ARMS[arm] if seed == 0 else s.CKPT / f"chosen_s{seed}" / "merged"


def replies(rest):
    """short_generate.py, with the limit of the training replies (--short) or with the chosen arm (--chosen SEED)."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--short", action="store_true")
    parser.add_argument("--chosen", type=int)
    a, rest = parser.parse_known_args(rest)
    from stopping import short_generate
    if a.short:
        s.PLAN["cap_test"] = LIMIT
    if a.chosen is not None:
        rest += ["--model", str(chosen(a.chosen)[1])]
    sys.argv = ["short_generate.py", *rest]
    return short_generate.main()


def verdicts(pairs):
    """[(question, text after the first </think>)] -> [(right, error)]"""
    from evaluation.reference import grade_math
    from stopping.long_tasks import BLOCK
    from stopping.settle_judge import judge
    made, programs = [None] * len(pairs), []
    for k, (q, text) in enumerate(pairs):
        if q["task"] == "math_boxed":
            made[k] = (bool(grade_math(str(q["answer"]), text)[0]), None)
        elif q["task"] == "options":
            made[k] = (public.stated(text, "ABCDEFGHIJ") == q["answer"], None)
        elif q["task"] == "instruction":
            missed = [r["kind"] for r in q["answer"] if not follows([r], text)]
            made[k] = (not missed, "missed " + "+".join(missed) if missed else None)
        else:
            found = BLOCK.findall(text)
            made[k] = (False, "no program")
            if found:
                programs.append((str(k), found[-1], q["tests"]))
    for key, said in judge(programs, first_failure=True, quiet=1).items() if programs else ():
        made[int(key)] = (said["status"] == "PASS", said["status"])
    return made


def grade(data, path):
    asked, rows = {r["id"]: r for r in c.read_rows(data)}, []
    found = list(c.keyed(c.read_rows(path), path).values())
    if any(q["task"] == "code_io" for q in asked.values()):
        from stopping.long_tasks import judge_workers
        from stopping.settle_judge import require
        require(judge_workers())
    tokenizer = c.tokenizer_of()
    close_id, last = chat.think_ids(tokenizer)[1], set(s.ends(tokenizer))
    whole = [r for r in found if r["finished"] and r["closed"]]
    text = lambda r: tokenizer.decode([t for t in r["token_ids"][r["thinking_tokens"]:] if t not in last], skip_special_tokens=True)  # noqa: E731
    said = dict(zip([(r["id"], r["sample"]) for r in whole], verdicts([(asked[r["id"]], text(r)) for r in whole])))
    for r in found:
        right, error = said.get((r["id"], r["sample"]), (False, "not finished"))
        rows.append({**{k: r[k] for k in ("id", "sample", "tokens", "thinking_tokens", "closed", "finished")}, "set": asked[r["id"]]["kind"], "knows": right, "benchmark": right, "error": error,
                     "closes": r["token_ids"].count(close_id), "reply": settle_grade.identity(r)})
    c.write_rows(settle_grade.grades_path(path), rows)
    for kind in KINDS:
        mine = [r for r in rows if r["set"] == kind]
        if mine:
            print(f"{kind}: {len(mine)} replies, right {sum(r['knows'] for r in mine)}", dict(collections.Counter(r["error"] or "-" for r in mine).most_common(6)))


# ---- the training replies ------------------------------------------------------------------------------------------------

def good(r):
    return r["knows"] and r["finished"] and r["closes"] == 1


def table(name, count, ids):
    """question -> [(reply, its grade)] by sample."""
    path = FOLDER / f"{name}.jsonl"
    made, graded = c.keyed(c.read_rows(path), path), c.keyed(c.read_rows(settle_grade.grades_path(path)))
    found = collections.defaultdict(list)
    for key in sorted(made):
        if graded[key]["reply"] != settle_grade.identity(made[key]):
            raise SystemExit(f"{path}: the grade of {key} belongs to another reply")
        found[key[0]].append((made[key], graded[key]))
    if set(found) != set(ids) or any(len(v) != count for v in found.values()):
        raise SystemExit(f"{path}: not every question has its {count} replies")
    return found


def target(answers):
    """The shortest right reply, if at least NEED are right: one alone may be a lucky guess."""
    right = [r for r, g in answers if good(g)]
    return min(right, key=lambda r: (r["tokens"], r["sample"]))["token_ids"] if len(right) >= NEED else None


def bank(number):
    questions = {r["id"]: r for r in c.read_rows(POOL / ("wide.train.jsonl" if number == 1 else "wide.second.jsonl"))}
    brief = table(f"brief{number}", BRIEF, questions)
    targets = {q: target(brief[q]) for q in questions}
    if c.SMOKE:             # hardly a reply of the real model ends inside the short limit
        targets = {q: t or min((r for r, _ in brief[q]), key=lambda r: r["tokens"])["token_ids"] for q, t in targets.items()}
    before = {r["id"]: r["target"]["B"] for r in c.read_rows(FOLDER / "examples1.jsonl")} if number == 2 else {}
    kept = [q for q in sorted(questions) if not targets[q]] if number == 2 else []
    targets.update({q: before[q] for q in kept})                # no second reply: the first one stays, so both arms learn from the same questions
    rows = [{"id": q, "kind": questions[q]["kind"], "prompt": questions[q]["prompt"], "matched": True, "target": {"B": targets[q]}} for q in sorted(questions) if targets[q]]
    plain = {q: v[0][0]["tokens"] for q, v in table("plain", 1, {r["id"] for r in c.read_rows(POOL / "wide.train.jsonl")}).items()}
    total = lambda mine, size: sum(size(r) for r in mine) or 1  # noqa: E731
    length, summary = lambda r: len(r["target"]["B"]), {}  # noqa: E731
    lines = [f"# Training replies, round {number}", "", f"The shortest right of {BRIEF} replies under the request for brevity, written by {'the base' if number == 1 else 'W'}; at least {NEED} of them right. Limit {LIMIT:,} tokens.", "",
             "| | questions | with a training reply | brief replies right | median tokens | 8k and more | shorter than an ordinary reply of the base |" + (" shorter than in round 1 | taken over from round 1 |" if number == 2 else ""),
             "| --- |" + " ---: |" * (8 if number == 2 else 6)]
    for kind in KINDS:
        mine, asked = [r for r in rows if r["kind"] == kind], [q for q in questions if questions[q]["kind"] == kind]
        x = summary[kind] = {"questions": len(asked), "targets": len(mine), "right": 100 * float(np.mean([good(g) for q in asked for _, g in brief[q]])), "median": statistics.median(map(length, mine)) if mine else None,
                             "long": sum(length(r) >= s.PLAN["edges"][1] for r in mine), "shorter": 100 * (1 - total(mine, length) / total(mine, lambda r: plain[r["id"]])),
                             **({"than_first": 100 * (1 - total(mine, length) / total(mine, lambda r: len(before[r["id"]]))), "kept": sum(r["id"] in kept for r in mine)} if number == 2 else {})}
        lines.append(f"| {kind} | {x['questions']} | {x['targets']} | {x['right']:.0f}% | {x['median'] or 0:,.0f} | {x['long']} | {x['shorter']:.0f}% |" + (f" {x['than_first']:.0f}% | {x['kept']} |" if number == 2 else ""))
    (s.ROOT / f"wide.bank{number}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (s.ROOT / f"wide.bank{number}.json").write_text(json.dumps(summary, indent=1))
    print("\n".join(lines))
    c.write_rows(FOLDER / f"examples{number}.jsonl", rows)
    if number == 1:
        c.write_rows(POOL / "wide.second.jsonl", [questions[r["id"]] for r in rows])
    few = {k: x["targets"] for k, x in summary.items() if x["targets"] < MIN_TARGETS}
    if few:
        raise c.Ends(f"too few training replies: {few}, {MIN_TARGETS} of every kind are needed. As written down, the round stops here")


def schedule(rows, seed):
    """Every update has EACH questions of every kind; a kind's questions all come once before any comes again."""
    from stopping import short_train
    order = {k: short_train.turns([r["id"] for r in rows if r["kind"] == k], random.Random(f"{seed}:wide:{k}")) for k in KINDS}
    return [{"target": [next(order[k]) for k in KINDS for _ in range(EACH)], "keep": []} for _ in range(UPDATES)]


def train(number, seed, out):
    from stopping import short_train
    if number is None:
        number = 1 if chosen(0)[0] == "W" else 2
    rows, arm = c.read_rows(FOLDER / f"examples{number}.jsonl"), "W" if number == 1 else "W2"
    plan, found = schedule(rows, seed), short_train.sequences(rows, "B", c.tokenizer_of())
    made_of = short_train.identity(plan, found, arm, seed)
    if (out / "done.json").exists():
        if json.loads((out / "done.json").read_text())["fingerprint"] != made_of:
            raise SystemExit(f"{out} was trained on something else. Move it away to train anew")
        return print("already trained")
    model, _ = short_train.train(plan, found, out, seed, made_of)
    short_train.finish(model, out, found, made_of, arm=arm, seed=seed)


def check():
    """Does the longest training reply fit on this card? Random tokens, nothing is kept."""
    import torch
    from stopping import short_train
    rng, group, out = random.Random(0), [str(k) for k in range(2)], s.CKPT / "check_wide"
    found = {(q, "target"): ([rng.randrange(50_000) for _ in range(LIMIT + 500)], 200) for q in group}
    c.remove(out)
    _, speed = short_train.train([{"target": group, "keep": []}] * 2, found, out, 0, "check")
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0
    c.write_rows(FOLDER / "check.json", [{"tokens": LIMIT + 500, "tokens_per_second": round(speed), "peak_gib": round(peak, 1)}])
    print(f"MEASURED: {speed:.0f} tokens/s at {LIMIT + 500} tokens, peak memory {peak:.0f} GiB")


# ---- what came out -------------------------------------------------------------------------------------------------------

def even(arm, base, parts, draws=first.DRAWS):
    """Mean over the kinds of (tokens saved in %, change of accuracy in points), each [estimate, low, high]: bootstrap over the questions of each kind. Every kind counts
    the same, whatever its length."""
    rng, saved, gained = np.random.default_rng(0), [], []
    for ids in parts:
        (t, a), (t0, a0) = first.per_question(arm, ids), first.per_question(base, ids)
        pick = np.vstack([np.arange(len(ids)), rng.integers(0, len(ids), (draws, len(ids)))])
        saved.append(100 * (1 - t[pick].sum(1) / t0[pick].sum(1)))
        gained.append(100 * (a - a0)[pick].mean(1))
    span = lambda x: [round(float(v), 2) for v in (x[0], *np.percentile(x[1:], (2.5, 97.5)))]  # noqa: E731
    return {"saved": span(np.mean(saved, 0)), "accuracy": span(np.mean(gained, 0))}


def holds(arm, old, against, kinds):
    """The rule for one arm. arm, old: even() of it and of E against the base; against: of it against E; kinds: its comparison with the base in every kind."""
    if arm["saved"][0] < old["saved"][0] + 5 or against["saved"][1] <= 0:
        return "not clearly shorter than E"
    if arm["accuracy"][0] < -2 or arm["accuracy"][1] < -4 or any(x["accuracy"][0] < -6 for x in kinds):
        return "loses too much"
    return "holds"


def choose(said, mean):
    """Of the arms that hold, the one that saves more; None when none does."""
    return max((a for a in said if said[a] == "holds"), key=lambda a: mean[a]["saved"][0], default=None)


def span(x, sign="+"):
    return f"{x[0]:{sign}.1f} [{x[1]:{sign}.1f}, {x[2]:{sign}.1f}]"


def cell(x):
    return f"{span(x['saved'], '')} / {span(x['accuracy'])}" if x else "-"


def endings(tables, groups):
    """How the replies end. Of the finished ones: whether a gain in accuracy is more than a gain in finishing."""
    lines = ["| | | not finished | second </think> | right of the finished | tokens of the answer |", "| --- | --- | ---: | ---: | ---: | ---: |"]
    for g, ids in groups.items():
        for name, t in tables.items():
            rows = [r for q in ids for r in t[q]]
            done, share = [r for r in rows if r["finished"]], lambda f, of: 100 * float(np.mean([f(r) for r in of])) if of else 0.0
            lines.append(f"| {g} | {name} | {share(lambda r: not r['finished'], rows):.1f}% | {share(lambda r: r['closes'] > 1, rows):.1f}% | {share(good, done):.1f}% | {np.mean([r['tokens'] - r['thinking_tokens'] for r in rows]):,.0f} |")
    return lines


def report():
    asked, whole = {r["id"]: r for r in c.read_rows(POOL / "wide.test.jsonl")}, first.grades(FOLDER / "test.base.jsonl")
    tables = {"base": {q: rows[BAND:] for q, rows in whole.items()}, **{a: first.grades(FOLDER / f"test.{a}.jsonl") for a in ARMS}}
    for name, t in {**tables, "base": whole}.items():
        if set(t) != set(asked) or {len(r) for r in t.values()} != {BAND + JUDGED if name == "base" else SAMPLES}:
            raise SystemExit(f"{name}: not every question has all its replies")
    length = {q: float(np.mean([r["thinking_tokens"] for r in rows[:BAND]])) for q, rows in whole.items()}
    kinds = {k: [q for q in sorted(asked) if asked[q]["kind"] == k] for k in KINDS}
    bands = {b: [q for q in sorted(asked) if s.band_of(length[q]) == b] for b in s.BANDS}
    seen = {name: public.views(t) for name, t in tables.items()}
    think = {name: v["thinking"] for name, v in seen.items()}
    result = {a: {v: {g: first.versus(seen[a][v], seen["base"][v], ids) for g, ids in {**kinds, **bands}.items()} for v in ("thinking", "whole")} for a in ARMS}
    mean = {a: even(think[a], think["base"], kinds.values()) for a in ARMS}
    against = {a: even(think[a], think["E"], kinds.values()) for a in ("W", "W2")}
    step = even(think["W2"], think["W"], kinds.values())
    said = {a: holds(mean[a], mean["E"], against[a], [result[a]["thinking"][k] for k in KINDS]) for a in against}
    went = choose(said, mean)
    lines = ["# The wider round", "", f"Goes on to the public sets: **{went or 'no arm'}**. " + " ".join(f"{a}: {x}." for a, x in said.items()), "",
             f"New questions, {TEST} of each kind, the kinds of instruction never trained on. All with the presence penalty of {s.PLAN['penalty']}. One training seed each. Base: {JUDGED} replies, arms: {SAMPLES}.", "",
             "## Thinking saved, % / change of accuracy, points [95% interval over questions]", "", "| | mean of the four kinds | " + " | ".join(f"{k} ({len(ids)})" for k, ids in kinds.items()) + " |", "| --- |" + " ---: |" * 5]
    lines += [f"| {a} | {cell(mean[a])} | " + " | ".join(cell(result[a]["thinking"][k]) for k in KINDS) + " |" for a in ARMS]
    lines += [f"| {a} against E | {cell(x)} | | | | |" for a, x in against.items()] + [f"| W2 against W | {cell(step)} | | | | |"]
    plain = {g: [float(x.mean()) for x in first.per_question(think["base"], ids)] for g, ids in {**kinds, **bands}.items() if ids}
    number = lambda g: f"{plain[g][0]:,.0f}, {100 * plain[g][1]:.1f}%" if g in plain else "-"  # noqa: E731
    lines += ["| base: thinking, right | | " + " | ".join(map(number, KINDS)) + " |", "", "## By the base's length of thinking (two other replies)", "", "| | " + " | ".join(f"{b} ({len(ids)})" for b, ids in bands.items()) + " |", "| --- |" + " ---: |" * len(bands)]
    lines += [f"| {a} | " + " | ".join(cell(result[a]["thinking"][b]) for b in bands) + " |" for a in ARMS] + ["| base: thinking, right | " + " | ".join(map(number, bands)) + " |"]
    lines += ["", "## How the replies end", "", *endings(tables, kinds)]
    if c.SMOKE:
        went = went or "W2"         # the last stage has to be tried too
    (s.ROOT / "wide.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (s.ROOT / "wide.json").write_text(json.dumps({"goes_on": went, "said": said, "mean": mean, "against_E": against, "W2_against_W": step, "result": result, "length": length}, indent=1))
    print("\n".join(lines))


def onward(verdict, arm, old):
    """Which recipe the larger model gets. arm, old: thinking saved by the new arm and by E in every group."""
    if any("loses too much" in x for x in verdict.values()):
        return "E"
    return "the new arm" if sum(arm[g] > old[g] for g in verdict) >= 3 else "E"


def meet():
    arm, groups, asked = chosen(0)[0], public.GROUPS, {}
    tables = {name: {} for name in ("base", "E", *(f"seed {k}" for k in again.SEEDS))}
    for name in public.LISTS:
        asked.update({r["id"]: r["set"] for r in c.read_rows(public.pool(name))})
        tables["base"].update(first.grades(public.FOLDER / f"{name}.base.jsonl"))
        for k in again.SEEDS:
            tables[f"seed {k}"].update(first.grades(MEET / f"{name}.{k}.jsonl"))
            for q, rows in first.grades(public.FOLDER / f"{name}.E{k}.jsonl").items():
                tables["E"].setdefault(q, []).extend(rows)
    new = f"{arm}, all seeds"
    tables[new] = {q: [r for k in again.SEEDS for r in tables[f"seed {k}"][q]] for q in asked}
    for name, t in tables.items():
        if set(t) != set(asked) or any(len(tables[new][q]) != len(tables["E"][q]) for q in asked):
            raise SystemExit(f"{name}: not every question has all its replies")
    think = {name: public.views(t)["thinking"] for name, t in tables.items()}
    parts = {g: [q for q in sorted(asked) if asked[q] in sets] for g, sets in groups.items()}
    sets = {n: [q for q in sorted(asked) if asked[q] == n] for n in public.SETS}
    result = {name: {g: first.versus(t, think["base"], ids) for g, ids in {**parts, **sets}.items()} for name, t in think.items() if name != "base"}
    verdict = {g: public.level(result[new][g], public.theirs(groups[g])) for g in groups}
    next_ = onward(verdict, *({g: result[name][g]["saved"][0] for g in groups} for name in (new, "E")))
    behind = [f"{g} ({x})" for g, x in verdict.items() if x != "on their level"]
    lines = [f"# {arm} on the public sets of ThinkingCap", "", f"On their level: **{', '.join(g for g in groups if verdict[g] == 'on their level') or 'nowhere'}**. Behind: **{', '.join(behind) or 'nowhere'}**. The larger model gets: **{next_}**.", "",
             "These sets showed what to change, so this is no fresh test. ThinkingCap is another and larger model (Qwen3.8-27B), its numbers are its maker's: two distances, each from its own base.", "",
             "## Thinking saved, % / change of accuracy, points [95% interval over questions]", "", "| | " + " | ".join(f"{g} ({len(ids)})" for g, ids in parts.items()) + " |", "| --- |" + " ---: |" * len(parts)]
    lines += [f"| {name} | " + " | ".join(cell(row[g]) for g in parts) + " |" for name, row in result.items()]
    lines += ["| ThinkingCap | " + " | ".join("{:.1f} / {:+.1f}".format(*public.theirs(groups[g])) for g in parts) + " |", "", "| | " + " | ".join(sets) + " |", "| --- |" + " ---: |" * len(sets)]
    lines += [f"| {name} | " + " | ".join(cell(result[name][n]) for n in sets) + " |" for name in ("E", new)]
    lines += ["| ThinkingCap | " + " | ".join("{:.1f} / {:+.1f}".format(*public.theirs((n,))) for n in sets) + " |", "", "## How the replies end", "", *endings({n: tables[n] for n in ("base", "E", new)}, parts)]
    (s.ROOT / "meet.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (s.ROOT / "meet.json").write_text(json.dumps({"arm": arm, "verdict": verdict, "onward": next_, "result": result}, indent=1))
    print("\n".join(lines))


def main():
    if sys.argv[1:2] == ["replies"]:
        return replies(sys.argv[2:])
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("sources", "draw", "check", "replies", "grade", "bank", "train", "report", "meet"))
    parser.add_argument("--data", type=Path)
    parser.add_argument("--replies", type=Path)
    parser.add_argument("--round", type=int, choices=(1, 2), help="train: without it, the round of the chosen arm")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path)
    a = parser.parse_args()
    {"sources": sources, "draw": draw, "check": check, "grade": lambda: grade(a.data, a.replies), "bank": lambda: bank(a.round), "train": lambda: train(a.round, a.seed, a.out), "report": report, "meet": meet}[a.what]()


if __name__ == "__main__":
    if main():
        chat.leave()
