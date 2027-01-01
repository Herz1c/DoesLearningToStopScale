"""Does arm E hold on new questions, with two more training seeds, on programs and on easy questions? (SHORT_CHAINS.md, "Added on 2027-01-01, second part") Processor only.

    python stopping/short_again.py easy         # GSM8K's test questions (needs a network)
    python stopping/short_again.py draw         # <root>/pool/again.jsonl
    python stopping/short_again.py report       # <root>/again.md and again.json

The questions are clear of every earlier study and of both lists of the first round, and were chosen before anything was generated on them. SOURCES,
SETTLE_RUN and data/ as in short_pools.py.
"""

import argparse
import collections
import json
import os
from pathlib import Path
import random
import re
import sys
import zipfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stopping import short_common as s  # noqa: E402
from stopping import settle_common as c, settle_lists as lists, short_limit as limit, short_pools, short_report as first  # noqa: E402

SEEDS = (0, 1) if c.SMOKE else (0, 1, 2)                    # 0 is the E of the first round
SIZES = {"math": 8, "choice": 4, "code": 4, "easy": 6} if c.SMOKE else {"math": 200, "choice": 60, "code": 120, "easy": 150}
BAND, JUDGED, SAMPLES = (2, 2, 2) if c.SMOKE else (4, 8, 4)   # the base's replies that only give a question its length; those compared; an arm's replies
GSM8K = ("openai/gsm8k", "main/test-00000-of-00001.parquet", "740312add88f781978c0658806c59bc2815b9866")
EASY, FOLDER, POOL = ("gsm8k", "harp_easy"), s.ROOT / "again", s.ROOT / "pool" / "again.jsonl"


def merged(seed):
    return s.CKPT / ("E" if seed == 0 else f"E_s{seed}") / "merged"


# ---- questions -------------------------------------------------------------------------------------------------------

def easy():
    import pandas as pd
    from huggingface_hub import hf_hub_download
    from stopping.long_tasks import MATH_SUFFIX, user
    repo, file, revision = GSM8K
    table = pd.read_parquet(hf_hub_download(repo, file, repo_type="dataset", revision=revision))
    rows = [{"prompt": user(q.strip() + MATH_SUFFIX), "answer": a.split("####")[-1].strip().replace(",", ""), "task": "math_boxed", "source": "gsm8k", "part": "gsm8k"}
            for q, a in zip(table["question"], table["answer"])]
    if len(rows) < 1000 or not all(re.fullmatch(r"-?\d+(\.\d+)?", r["answer"]) for r in rows):
        raise SystemExit("this is not GSM8K's test file")
    c.write_rows(FOLDER / "gsm8k.jsonl", rows)
    print(f"GSM8K: {len(rows)} questions")


def harp_easy(sources, drop):
    """Contest problems of HARP's two lowest levels, which the other pools leave out; the other rules as in long_tasks.math_rows."""
    from stopping.long_tasks import MATH_SUFFIX, user
    archive = zipfile.ZipFile(f"{sources}/HARP.jsonl.zip")
    rows = []
    for r in map(json.loads, archive.open(archive.namelist()[0])):
        answer = str(r["answer"]).strip().strip("$").strip()
        if r["contest"].startswith("AIME") or int(r["level"]) > 2 or str(r["multiple_choice_only"]) == "True" or not re.fullmatch(r"[-+0-9./ ]+", answer) or drop(r["problem"]):
            continue
        rows.append({"prompt": user(r["problem"].strip() + MATH_SUFFIX), "answer": answer, "task": "math_boxed", "source": "harp", "part": "harp_easy"})
    return rows


def choose(built, drop, old, sizes):
    """domain -> candidates; the rows of the list. Not in the old ones, none told twice, in an order fixed by a seed. Half of the easy ones from each source."""
    made, seen = [], []
    for kind, rows in built.items():
        domain = "math" if kind in EASY else kind
        rows = list({r["id"]: r for r in (lists.plain(r, domain) for r in rows) if r["id"] not in old and not drop(lists.question_text(r))}.values())
        rows = sorted(rows, key=lambda r: r["id"])
        random.Random(f"again:order:{kind}").shuffle(rows)
        rows = lists.without_twins(rows)
        rows = (lists.clear_of(seen, rows) if seen else rows)[:sizes[kind]]
        print(f"{kind}: {len(rows)} of {sizes[kind]}", dict(collections.Counter(r["part"] for r in rows)))
        if len(rows) < 0.8 * sizes[kind]:
            raise SystemExit(f"too few new questions: {kind}")
        made += rows
        seen += rows
    return made


def draw():
    if POOL.exists():
        return print("already there")
    from stopping import long_tasks as lt
    sources = os.environ.get("SOURCES", "")
    if not sources or not Path(sources).is_dir():
        raise SystemExit(f"the sources of the questions are missing: SOURCES={sources}")
    paths, absent = lists.earlier()
    mine = [s.ROOT / "pool" / f"{n}.jsonl" for n in ("dev", "train")]
    against = lists.public() + paths + short_pools.candidates_of_settle() + mine
    drop = lists.overlap(against)
    half = SIZES["easy"] // 2
    sizes = {**{d: SIZES[d] for d in ("math", "choice", "code")}, "gsm8k": half, "harp_easy": SIZES["easy"] - half}
    gsm = c.read_rows(FOLDER / "gsm8k.jsonl")
    built = {"math": lt.math_rows(sources, sizes["math"] * 3 // 2 + 12, random.Random("again:math"), drop),
             "code": lt.code_rows(sources, sizes["code"] * 3 // 2 + 10, random.Random("again:code"), drop, lists.reference_judge),
             "choice": lt.choice_rows(sources, sizes["choice"] * 3 + 20, random.Random("again:choice"), drop, None),
             "gsm8k": random.Random("again:gsm8k").sample(gsm, min(len(gsm), 4 * half)), "harp_easy": harp_easy(sources, drop)}
    rows = choose(built, drop, {r["id"] for p in mine for r in c.read_rows(p)}, sizes)
    random.Random("again:mix").shuffle(rows)
    c.write_rows(POOL.with_name("again.against.jsonl"), [{"file": str(p), "sha256": c.digest(p)} for p in against] + [{"absent": absent}])
    c.write_rows(POOL, rows)
    print(f"{len(rows)} questions, clear of {len(against)} files" + (f"; NOT of {absent}" if absent else ""))


# ---- what came out -----------------------------------------------------------------------------------------------------

def parts_of(questions, band):
    """The groups of questions. band: id -> length band, from replies that are not compared."""
    ids = sorted(questions)
    worded = [q for q in ids if questions[q]["domain"] != "code"]
    programs, long = [q for q in ids if questions[q]["domain"] == "code"], [q for q in worded if band[q] in s.LONG]
    return {"all but programs": worded, "long": long, "long math": [q for q in long if questions[q]["domain"] == "math"], **{b: [q for q in worded if band[q] == b] for b in s.BANDS},
            "choice": [q for q in worded if questions[q]["domain"] == "choice"], "easy": [q for q in ids if questions[q]["part"] in EASY],
            "programs": programs, "long programs": [q for q in programs if band[q] in s.LONG]}


def repeats(seeds, pooled):
    """The first rule. seeds: for each seed, pooled: for all together, the comparisons by group."""
    if any(not x[g] for x in (*seeds, pooled) for g in ("long", "long math")) or pooled["long"]["questions"] < s.PLAN["min_long"]:
        return "too few long questions"
    if any(x["long"]["saved"][0] < 10 or x["long"]["saved"][1] <= 0 for x in seeds):
        return "does not repeat: a seed saves too little"
    if any(x["long"]["accuracy"][0] < -4 for x in seeds) or pooled["long"]["accuracy"][0] < -2 or pooled["long"]["accuracy"][1] < -4 or pooled["long math"]["accuracy"][0] < -2:
        return "does not repeat: loses too much"
    return "repeats"


def carries(row):
    """The second rule, for programs and for easy questions."""
    if not row:
        return "nothing to compare"
    return "holds" if row["saved"][0] >= 10 and row["saved"][1] > 0 and row["accuracy"][0] >= -3 and row["accuracy"][1] >= -8 else "does not hold"


def report():
    questions = {r["id"]: r for r in c.read_rows(POOL)}
    whole = limit.known(first.grades(FOLDER / "base.jsonl"))
    base = {q: rows[BAND:] for q, rows in whole.items()}
    thinking = {q: float(np.mean([r["thinking_tokens"] for r in rows[:BAND]])) for q, rows in whole.items()}
    arms = {f"E, seed {k}": limit.known(first.grades(FOLDER / f"E{k}.jsonl")) for k in SEEDS}
    for name, table in {"base": whole, **arms}.items():
        if set(table) != set(questions) or {len(r) for r in table.values()} != {BAND + JUDGED if name == "base" else SAMPLES}:
            raise SystemExit(f"{name}: not every question has all its replies")
    arms["E, all seeds"] = {q: [r for t in arms.values() for r in t[q]] for q in questions}
    parts = parts_of(questions, {q: s.band_of(x) for q, x in thinking.items()})
    limits = limit.cut(base, FOLDER / "base.jsonl")
    result = {name: {g: first.versus(t, base, ids) for g, ids in parts.items()} for name, t in {**arms, **{f"base, limit {k}": t for k, t in limits.items()}}.items()}
    for name in result:                     # programs were not cut
        if "limit" in name:
            result[name].update({"programs": None, "long programs": None})
    compared = ("all but programs", "long", "long math")
    leads = {name: {g: limit.lead(t, [*limits.values(), base], parts[g]) for g in compared} for name, t in arms.items()}
    pooled, lead = result["E, all seeds"], leads["E, all seeds"]["long"]
    verdict = {"repeats": repeats([result[f"E, seed {k}"] for k in SEEDS], pooled), "against a limit": limit.word(lead), "programs": carries(pooled["programs"]), "easy": carries(pooled["easy"])}
    onward = verdict["repeats"] == "repeats" and bool(lead) and lead[0] > 0
    spread = [result[f"E, seed {k}"]["long"]["saved"][0] for k in SEEDS] if parts["long"] else []
    shapes = {name: first.shape(t, base) for name, t in {"base": base, **arms}.items()}
    kept = lambda t: [r["right_format"] for q in parts["choice"] for r in t[q] if r["correct"]]  # noqa: E731
    lines = ["# Arm E again: new questions, more seeds, programs, easy questions", "", f"On to a larger model: **{'yes' if onward else 'no'}**. All with the presence penalty of {s.PLAN['penalty']}.", "",
             f"- Long questions, {len(SEEDS)} seeds: **{verdict['repeats']}** (saved by seed: {', '.join(f'{x:.0f}%' for x in spread) or '-'}).",
             f"- Against a fixed limit, long questions: **{verdict['against a limit']}** ({limit.span(lead)} points at the same number of tokens).",
             f"- Programs, never trained on: **{verdict['programs']}**.", f"- Easy questions: **{verdict['easy']}**.", "",
             f"Base: {JUDGED} replies a question; {BAND} others give a question its length. Each seed: {SAMPLES}. Right whatever the format.", "",
             "## Tokens saved / change of accuracy in points [95% interval over questions]", "", "| | " + " | ".join(f"{g} ({len(ids)})" for g, ids in parts.items()) + " |", "| --- |" + " ---: |" * len(parts)]
    lines += [f"| {name} | " + " | ".join(limit.cell(x) for x in row.values()) + " |" for name, row in result.items()]
    plain = {g: [float(np.mean(x)) for x in first.per_question(base, ids)] for g, ids in parts.items() if ids}
    lines += ["| base: tokens, right | " + " | ".join(f"{plain[g][0]:,.0f}, {100 * plain[g][1]:.1f}%" if g in plain else "-" for g in parts) + " |"]
    lines += ["", "## Accuracy above the base stopped at the same mean number of tokens", "", "| | " + " | ".join(compared) + " |", "| --- | ---: | ---: | ---: |"]
    lines += [f"| {name} | " + " | ".join(limit.span(x) for x in row.values()) + " |" for name, row in leads.items()]
    lines += ["", "## How the replies end", "", "| | not finished | second </think> | tokens after the first </think> | format as asked for, of the right options |", "| --- | ---: | ---: | ---: | ---: |"]
    for name, t in {"base": base, **arms}.items():
        x, right = shapes[name], kept(t)
        lines.append(f"| {name} | {x['unfinished']:.1f}% | {x['twice']:.1f}% | {x['after']} | " + (f"{100 * np.mean(right):.1f}% |" if right else "- |"))
    (s.ROOT / "again.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (s.ROOT / "again.json").write_text(json.dumps({"onward": onward, "verdict": verdict, "result": result, "lead": leads, "shapes": shapes, "thinking": thinking}, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("easy", "draw", "report"))
    {"easy": easy, "draw": draw, "report": report}[parser.parse_args().what]()
