"""Arm E on six public sets that ThinkingCap was also measured on: where does our recipe fall short? (SHORT_CHAINS.md, "Added on 2027-01-02")

    python stopping/short_public.py questions                                             # downloads, needs a network
    python stopping/short_public.py grade --data <root>/pool/public.few.jsonl --replies <root>/public/few.base.jsonl
    python stopping/short_public.py report                                                # <root>/public.md and public.json

Questions, prompts and graders are those of evaluation/reference.py, the replies come from short_generate.py. Nothing was ever trained on these sets.
Besides the packages of the rest: emoji syllapy langdetect nltk immutabledict absl-py (the verifiers of IFBench).
"""

import argparse
import collections
import json
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stopping import short_common as s  # noqa: E402
from evaluation import chat, reference  # noqa: E402
from stopping import settle_common as c, settle_grade, settle_lists as lists, short_again as again, short_report as first  # noqa: E402

SETS = ("aime26", "hmmt_feb26", "hmmt_nov25", "livecodebench", "ifbench", "mmlu_pro")
SIZES = {"aime26": 30, "hmmt_feb26": 33, "hmmt_nov25": 30, "livecodebench": 175, "ifbench": 300, "mmlu_pro": 1000}
GROUPS = {"mathematics": SETS[:3], "programs": ("livecodebench",), "instructions": ("ifbench",), "knowledge": ("mmlu_pro",)}
# one file of questions each: its sets; replies of the base; replies of each seed of E. Small sets get more replies
LISTS = {"few": (GROUPS["mathematics"], 8, 4), "more": (("livecodebench", "ifbench"), 4, 2), "many": (("mmlu_pro",), 2, 1)}
if c.SMOKE:
    LISTS = {name: (sets, 2, 1) for name, (sets, _, _) in LISTS.items()}
MODELS = ("base", *(f"E{k}" for k in again.SEEDS))
# ThinkingCap-Qwen3.8-27B, its model card (read on 2027-01-01): accuracy and mean thinking tokens of Qwen3.8-27B and of theirs
THEIRS = {"aime26": (98.13, 94.27, 15663, 10934), "hmmt_feb26": (95.83, 94.70, 23211, 18099), "hmmt_nov25": (97.08, 96.04, 14443, 10037),
          "livecodebench": (91.14, 91.21, 28395, 22645), "ifbench": (79.75, 79.71, 7961, 4266), "mmlu_pro": (85.54, 84.67, 3725, 1591)}
FOLDER, BENCH, FAULTS = s.ROOT / "public", s.ROOT / "bench_public", 0.02
STATED = re.compile(r"(?i:answer)(?i:\s+is)?[\s:*$(\\]*(?:(?:boxed|text|mathbf|textbf|mathrm)\{[\s$\\]*)*\(?([B-HJ]|[AI](?!\s+[a-z]))(?![\w'])")
BOXED = re.compile(r"\\boxed\{[\s$\\]*(?:(?:text|mathbf|textbf|mathrm)\{)?\(?([A-J])(?![\w'])")


def pool(name):
    return s.ROOT / "pool" / f"public.{name}.jsonl"


# ---- questions -----------------------------------------------------------------------------------------------------

def bare(question):
    """The problem without the sentence that every question of its set begins with."""
    text = question["messages"][-1]["content"]
    return text.split("\n\n", 1)[1] if question["grader"] in ("math", "choice") else text


def rows_of(questions, drop):
    """What short_generate.py and "grade" read; a question too close to a training question is left out. "domain" only lets the row through there."""
    kept, lost = [], collections.Counter()
    for q in questions:
        if drop(bare(q)):
            lost[q["set"]] += 1
            continue
        kept.append({"domain": {"math": "math", "code": "code"}.get(q["grader"], "choice"), "prompt": q["messages"], **{k: v for k, v in q.items() if k not in ("messages", "seed_index")}})
    return kept, lost


def questions():
    reference.SETS = SETS                   # without GPQA-Diamond: its terms have to be accepted by a person
    reference.prepare(BENCH)
    found = collections.defaultdict(list)
    for q in reference.read_jsonl(reference.layout(BENCH)["questions"]):
        found[q["set"]].append(q)
    wrong = {n: len(found[n]) for n in SETS if len(found[n]) != SIZES[n]}
    if wrong:
        raise SystemExit(f"not the sets that were written down: {wrong} instead of {SIZES}")
    ready(found["ifbench"])
    drop = lists.overlap([s.ROOT / "pool" / "train.jsonl"])
    for name, (sets, _, _) in LISTS.items():
        rows, lost = rows_of([q for n in sets for q in (found[n][:2] if c.SMOKE else found[n])], drop)
        c.write_rows(pool(name), rows)
        print(f"{name}: {len(rows)} questions" + (f"; left out, too close to a training question: {dict(lost)}" if lost else ""))


def ready(prompts=()):
    """Do the graders work here? Known programs of both kinds through the sandbox, and a reply to every prompt of IFBench."""
    path = BENCH / "trial.jsonl"
    case = lambda kind, given, wanted: json.dumps([{"input": given, "output": wanted, "testtype": kind}])  # noqa: E731
    c.write_rows(path, [{"id": "stdin", "public": case("stdin", "1\n", "2\n"), "private": case("stdin", "5\n", "6\n"), "metadata": "{}"},
                        {"id": "call", "public": case("functional", "1", "2"), "private": case("functional", "5", "6"), "metadata": json.dumps({"func_name": "next"})}])
    method = "class Solution:\n    def next(self, x: int) -> int:\n        return {}\n"
    trial = [("a", "stdin", "print(int(input()) + 1)"), ("b", "stdin", "print(2)"), ("c", "call", method.format("x + 1")), ("d", "call", method.format("2"))]
    said = reference.run_code(trial, path, 2)
    if [said[k][0] for k in "abcd"] != [True, False, True, False]:
        raise SystemExit(f"the sandbox for LiveCodeBench does not judge right here: {said}")
    if prompts:
        try:
            check = reference.load_ifbench(reference.layout(BENCH)["ifbench"])
        except ImportError as error:
            raise SystemExit(f"{error}: pip install emoji syllapy langdetect nltk immutabledict absl-py") from error
        broken = []
        for q in prompts:
            try:
                check(q, "This is a short reply. It has two sentences.\n\nAnd a second part.")
            except Exception as error:      # noqa: BLE001
                broken.append(f"{q['id']}: {type(error).__name__}: {str(error)[:100]}")
        if len(broken) > FAULTS * len(prompts):
            raise SystemExit(f"{len(broken)} of {len(prompts)} prompts of IFBench cannot be checked here: {broken[:3]}")
        print(f"IFBench: {len(prompts) - len(broken)} of {len(prompts)} prompts can be checked {broken[:3] or ''}")


# ---- grading -------------------------------------------------------------------------------------------------------

def stated(text, letters):
    """The last option named as the answer, in whatever form."""
    found = STATED.findall(text) or BOXED.findall(text)
    last = text.strip().split("\n")[-1].strip(" *$().")
    return found[-1] if found else last if len(last) == 1 and last in letters else None


def run_programs(items, tests, workers):
    """[(key, question, program)] -> key -> (passed, error). Out of time or without a verdict: once more, alone in its process and with half the load."""
    found, size = {}, max(1, workers // 2)
    for start in range(0, len(items), 100):             # the tests are large
        found.update(reference.run_code(items[start:start + 100], tests, workers))
    again_ = [x for x in items if found[x[0]][0] is None or "time limit" in (found[x[0]][1] or "")]
    for start in range(0, len(again_), size):
        few = again_[start:start + size]
        found.update(reference.run_code(few, tests, len(few)))
    return found


def verdicts(pairs, workers):
    """[(question, text after the first </think>)] -> [(right, right as the benchmark counts, error)]; None where a grader broke."""
    made, programs, check = [None] * len(pairs), [], None
    for k, (q, text) in enumerate(pairs):
        try:
            if q["grader"] == "math":
                right, error = reference.grade_math(q["answer"], text)
                made[k] = (right, right, error)
            elif q["grader"] == "choice":
                strict, error = reference.grade_choice(q, text)
                made[k] = (strict or stated(text, q["letters"]) == q["answer"], strict, error)
            elif q["grader"] == "ifbench":
                check = check or reference.load_ifbench(reference.layout(BENCH)["ifbench"])
                right, error = check(q, text)
                made[k] = (right, right, error)
            else:
                program = reference.code_block(text)
                made[k] = (False, False, "no_code_block")
                if program is not None:
                    programs.append((k, q["id"], program))
        except Exception as error:      # noqa: BLE001 -- counted, and too many of them stop this
            made[k] = (None, None, f"grader: {type(error).__name__}: {str(error)[:120]}")
    for k, (right, error) in run_programs(programs, reference.layout(BENCH)["tests"], workers).items() if programs else ():
        made[k] = (right, right, error)
    return made


def grade(a):
    from stopping.long_tasks import judge_workers
    asked, out = {r["id"]: r for r in c.read_rows(a.data)}, settle_grade.grades_path(a.replies)
    replies = list(c.keyed(c.read_rows(a.replies), a.replies).values())
    ready()
    tokenizer = c.tokenizer_of()
    close_id, last = chat.think_ids(tokenizer)[1], set(s.ends(tokenizer))
    whole = [r for r in replies if r["finished"] and r["closed"]]
    text = lambda r: tokenizer.decode([t for t in r["token_ids"][r["thinking_tokens"]:] if t not in last], skip_special_tokens=True)  # noqa: E731
    found = dict(zip([(r["id"], r["sample"]) for r in whole], verdicts([(asked[r["id"]], text(r)) for r in whole], judge_workers())))
    rows = []
    for r in replies:
        right, strict, error = found.get((r["id"], r["sample"]), (False, False, "not finished"))
        rows.append({**{k: r[k] for k in ("id", "sample", "tokens", "thinking_tokens", "closed", "finished")}, "set": asked[r["id"]]["set"], "knows": right, "benchmark": strict, "error": error,
                     "closes": r["token_ids"].count(close_id), "reply": settle_grade.identity(r)})
    for name in dict.fromkeys(r["set"] for r in rows):
        mine = [r for r in rows if r["set"] == name]
        broken = [r for r in mine if r["knows"] is None]
        print(f"{name}: {len(mine)} replies, right {sum(bool(r['knows']) for r in mine)}, grader broke {len(broken)};", dict(collections.Counter(re.sub(r"\d+", "N", r["error"] or "-")[:60] for r in mine).most_common(6)))
        if len(broken) > FAULTS * len(mine):
            raise SystemExit(f"{name}: the grader broke on {len(broken)} of {len(mine)} replies, which is no result: {broken[0]['error']}")
    c.write_rows(out, [{**r, "knows": bool(r["knows"]), "benchmark": bool(r["benchmark"])} for r in rows])


# ---- what came out ---------------------------------------------------------------------------------------------------

def views(table):
    """Three readings of the same replies. thinking: tokens before the answer, as ThinkingCap counts; whole: all tokens; benchmark: right as the benchmark says, format
    included and a second </think> no fault."""
    right = lambda r: r["knows"] and r["finished"] and r["closes"] == 1  # noqa: E731
    change = lambda f: {q: [f(r) for r in rows] for q, rows in table.items()}  # noqa: E731
    return {"thinking": change(lambda r: {**r, "tokens": r["thinking_tokens"], "correct": right(r)}), "whole": change(lambda r: {**r, "correct": right(r)}),
            "benchmark": change(lambda r: {**r, "tokens": r["thinking_tokens"], "correct": r["benchmark"] and r["finished"]})}


def theirs(sets):
    """ThinkingCap on these sets taken together: thinking saved in %, change of accuracy in points, both with every question counting the same."""
    n = [SIZES[x] for x in sets]
    base, short = (sum(k * THEIRS[x][at] for k, x in zip(n, sets)) for at in (2, 3))
    return 100 * (1 - short / base), sum(k * (THEIRS[x][1] - THEIRS[x][0]) for k, x in zip(n, sets)) / sum(n)


def level(row, target):
    """The rule, by group. row: E against the base, thinking tokens; target: what theirs() says."""
    saved, accuracy = row["saved"], row["accuracy"]
    few = saved[0] < target[0] - 5 or saved[1] <= 0
    wrong = accuracy[0] < max(target[1] - 2, -3) or accuracy[1] < -6
    return "saves too little and loses too much" if few and wrong else "saves too little" if few else "loses too much" if wrong else "on their level"


def matched(arm, base, ids):
    """Saving of the typical question: one minus the geometric mean of the questions' own ratios."""
    (a, _), (b, _) = first.per_question(arm, ids), first.per_question(base, ids)
    return 100 * (1 - float(np.exp(np.mean(np.log(a / b)))))


def report():
    tables, sets = {}, {}
    for model in MODELS:
        tables[model] = {}
        for name, (_, of_base, of_seed) in LISTS.items():
            asked, found = {r["id"]: r["set"] for r in c.read_rows(pool(name))}, first.grades(FOLDER / f"{name}.{model}.jsonl")
            if set(found) != set(asked) or {len(r) for r in found.values()} != {of_base if model == "base" else of_seed}:
                raise SystemExit(f"{name}.{model}: not every question has all its replies")
            tables[model].update(found)
            sets.update(asked)
    seeds = [m for m in MODELS if m != "base"]
    tables["E"] = {q: [r for m in seeds for r in tables[m][q]] for q in sets}
    shown, ids = {name: views(t) for name, t in tables.items()}, {n: [q for q in sorted(sets) if sets[q] == n] for n in SETS}
    parts = {**ids, **{g: [q for n in names for q in ids[n]] for g, names in GROUPS.items() if len(names) > 1}}
    result = {m: {v: {g: first.versus(shown[m][v], shown["base"][v], members) for g, members in parts.items()} for v in ("thinking", "whole", "benchmark")} for m in (*seeds, "E")}
    mine = result["E"]
    of_group = lambda g: g if g in parts else GROUPS[g][0]  # noqa: E731
    verdict = {g: level(mine["thinking"][of_group(g)], theirs(names)) for g, names in GROUPS.items()}
    behind = [g for g, x in verdict.items() if x != "on their level"]
    typical = {g: matched(shown["E"]["thinking"], shown["base"]["thinking"], members) for g, members in parts.items()}
    mean = lambda v, k: float(np.mean([mine[v][n][k][0] for n in SETS]))  # noqa: E731
    average = {"saved": mean("thinking", "saved"), "accuracy": mean("thinking", "accuracy"), "benchmark": mean("benchmark", "accuracy"),
               "theirs": [float(np.mean([theirs((n,))[k] for n in SETS])) for k in (0, 1)]}
    share = lambda rows, f: 100 * float(np.mean([f(r) for r in rows]))  # noqa: E731
    span = lambda x, sign="+": f"{x[0]:{sign}.1f} [{x[1]:{sign}.1f}, {x[2]:{sign}.1f}]"  # noqa: E731
    lines = ["# Arm E on the public sets of ThinkingCap", "", "On their level: **" + (", ".join(g for g in GROUPS if g not in behind) or "nowhere") + "**. Behind: **" + (", ".join(f"{g} ({verdict[g]})" for g in behind) or "nowhere") + "**.", "",
             f"Qwen3.5-4B with the presence penalty of {s.PLAN['penalty']} in base and E; {len(seeds)} seeds of E together. ThinkingCap is another and larger model (Qwen3.8-27B), its numbers are its maker's.",
             "So this compares two distances, each from its own base. It is no contest between two models.", "",
             "| | questions | base: thinking, right | thinking saved, % | typical question | accuracy, points | as the benchmark counts | ThinkingCap: saved, accuracy |", "| --- |" + " ---: |" * 7]
    for g, members in parts.items():
        tokens, right = (float(x.mean()) for x in first.per_question(shown["base"]["thinking"], members))
        target = theirs(GROUPS.get(g, (g,)))
        lines.append(f"| {g} | {len(members)} | {tokens:,.0f}, {100 * right:.1f}% | {span(mine['thinking'][g]['saved'], '')} | {typical[g]:.0f} | {span(mine['thinking'][g]['accuracy'])} | {span(mine['benchmark'][g]['accuracy'])} | {target[0]:.1f}, {target[1]:+.1f} |")
    lines += [f"| **mean of the six sets** | | | {average['saved']:.1f} | | {average['accuracy']:+.1f} | {average['benchmark']:+.1f} | {average['theirs'][0]:.1f}, {average['theirs'][1]:+.1f} |", "",
              "## By seed: thinking saved / accuracy", "", "| | " + " | ".join(parts) + " |", "| --- |" + " ---: |" * len(parts)]
    lines += [f"| {m} | " + " | ".join(f"{x['saved'][0]:.0f}% / {x['accuracy'][0]:+.1f}" for x in result[m]["thinking"].values()) + " |" for m in (*seeds, "E")]
    lines += ["", "## How the replies end: base / E", "", "| | not finished | second </think> | tokens of the answer | right as the benchmark counts |", "| --- | ---: | ---: | ---: | ---: |"]
    for n in SETS:
        pair = [[r for q in ids[n] for r in tables[m][q]] for m in ("base", "E")]
        both = lambda f, form: " / ".join(form.format(f(rows)) for rows in pair)  # noqa: B023,E731
        lines.append(f"| {n} | " + " | ".join((both(lambda x: share(x, lambda r: not r["finished"]), "{:.1f}%"), both(lambda x: share(x, lambda r: r["closes"] > 1), "{:.1f}%"),
                                               both(lambda x: np.mean([r["tokens"] - r["thinking_tokens"] for r in x]), "{:,.0f}"), both(lambda x: share(x, lambda r: r["benchmark"] and r["finished"]), "{:.1f}%"))) + " |")
    (s.ROOT / "public.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (s.ROOT / "public.json").write_text(json.dumps({"verdict": verdict, "behind": behind, "average": average, "result": result, "typical": typical, "theirs": {g: theirs(GROUPS.get(g, (g,))) for g in parts}}, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("questions", "grade", "report"))
    parser.add_argument("--data", type=Path)
    parser.add_argument("--replies", type=Path)
    arguments = parser.parse_args()
    grade(arguments) if arguments.what == "grade" else {"questions": questions, "report": report}[arguments.what]()
