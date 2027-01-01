"""Is arm E better than simply stopping the base after a fixed number of tokens, when both have the presence penalty? (SHORT_CHAINS.md, "Added on 2027-01-01, second part")

    python stopping/short_limit.py answers --data runs/short/pool/dev.jsonl --replies runs/short/penalty/base.jsonl --first 0 --samples 8       # GPU
    python stopping/short_limit.py report           # <root>/limit.md and limit.json (processor)

short_cap.py did this for the base without the penalty. Here any file of replies can be cut, by the model that wrote it. "answers" cuts the thinking
after each limit, closes it and makes the model answer; it writes <replies without .jsonl>.limit.jsonl: id, sample, cap, tokens, correct. A reply
whose thinking ends before a limit is not in it: it stays as it is. Programs are left out, a forced answer is no fair try at one.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stopping import short_common as s  # noqa: E402
from evaluation import chat  # noqa: E402
from stopping import settle_common as c, short_cap, short_report as first  # noqa: E402

LIMITS = s.PLAN["caps"] if c.SMOKE else (8192, 12288, 16384, 24576, 32768)
DRAWS = 2000


def limit_path(replies):
    return Path(str(replies)[:-len(".jsonl")] + ".limit.jsonl")


def answers(a):
    out = limit_path(a.replies)
    c.claim(out, replies=c.digest(a.replies), data=c.digest(a.data), caps=LIMITS, samples=[a.first, a.samples], model=c.model_identity(a.model))
    questions = {r["id"]: r for r in c.read_rows(a.data)}
    have = {(r["id"], r["sample"], r["cap"]) for r in c.read_rows(out)}
    tokenizer, jobs = c.tokenizer_of(), []
    for r in c.read_rows(a.replies):
        q = questions[r["id"]]
        if not a.first <= r["sample"] < a.first + a.samples or q["task"] == "code_io":
            continue
        for cap in LIMITS:
            if c.thinking_end(r) > cap and (r["id"], r["sample"], cap) not in have:
                ids = c.closing(tokenizer, r["token_ids"][:cap], "newline", c.HEADER[q["task"]])
                jobs.append(((r["id"], r["sample"], cap, len(ids)), chat.prompt_ids(tokenizer, q["prompt"]) + ids, c.read_settings(q["task"])))
    print(f"{out}: {len(have)} there, {len(jobs)} to go", flush=True)
    if not jobs:
        c.appender(out).close()
        return False
    engine = c.Stream(max(len(ids) for _, ids, _ in jobs) + 64, 64, a.model)
    with c.appender(out) as stream:
        def done(key, output):
            q = questions[key[0]]
            stream.write(json.dumps({"id": key[0], "sample": key[1], "cap": key[2], "tokens": key[3] + len(output.token_ids),
                                     "correct": bool(short_cap.right(q, c.answer_of(q["task"], output.text)))}) + "\n")
            stream.flush()
        engine.run(jobs, done, "forced answers", len(jobs))
    return True


# ---- reading it --------------------------------------------------------------------------------------------------

def known(table):
    """Right whatever the format: the last stated answer (the last program) is right, the reply ended and closed its thinking once."""
    return {q: [{**r, "right_format": bool(r["correct"]), "correct": bool(r["knows"] and r["finished"] and r["closes"] == 1)} for r in rows] for q, rows in table.items()}


def cut(table, replies):
    """limit -> the same replies, those thinking longer than the limit cut there."""
    cuts = {(r["id"], r["sample"], r["cap"]): r for r in c.read_rows(limit_path(replies))}
    return {cap: first.capped(table, cuts, cap, None) for cap in LIMITS}


def lead(arm, points, ids):
    """Accuracy of the arm minus that of the fixed limits at the arm's mean number of tokens, in points: [estimate, low, high], bootstrap over questions.
    points: the base under each limit and without one; between two limits a straight line."""
    if not ids:
        return None
    pick = np.vstack([np.arange(len(ids)), np.random.default_rng(0).integers(0, len(ids), (DRAWS, len(ids)))])
    mean = lambda table: [x[pick].mean(1) for x in first.per_question(table, ids)]  # noqa: E731
    (tokens, right), curve = mean(arm), np.array([mean(t) for t in points])       # curve: points x (tokens, accuracy) x draws
    found = []
    for d in range(len(pick)):
        order = np.argsort(curve[:, 0, d])
        found.append(100 * (right[d] - np.interp(tokens[d], curve[order, 0, d], curve[order, 1, d])))
    return [round(float(x), 2) for x in (found[0], *np.percentile(found[1:], (2.5, 97.5)))]


def word(found):
    """The rule: the whole interval on one side of zero, or undecided."""
    return "nothing to compare" if not found else "better" if found[1] > 0 else "worse" if found[2] < 0 else "undecided"


def span(x, sign="+"):
    return f"{x[0]:{sign}.1f} [{x[1]:{sign}.1f}, {x[2]:{sign}.1f}]" if x else "-"


def cell(x):
    return f"{x['saved'][0]:.0f}% [{x['saved'][1]:.0f}, {x['saved'][2]:.0f}] / {span(x['accuracy'])}" if x else "-"


def report():
    folder, found = s.ROOT / "penalty", json.loads((s.ROOT / "dev.tags.json").read_text())
    base, e, b = (known(first.grades(folder / f"{n}.jsonl")) for n in ("base", "E", "B"))
    parts = {g: ids for g, ids in first.groups(found, sorted(base)).items() if g in ("all", "long", "long math", "choice")}
    limits, both = cut(base, folder / "base.jsonl"), cut(e, folder / "E.jsonl")
    points = [*limits.values(), base]
    leads = {name: {g: lead(table, points, ids) for g, ids in parts.items()} for name, table in (("E", e), ("B", b))}
    result = {name: {g: first.versus(table, base, ids) for g, ids in parts.items()} for name, table in
              (("E", e), *((f"base, limit {k}", t) for k, t in limits.items()), *((f"E, limit {k}", t) for k, t in both.items()))}
    verdict = word(leads["E"]["long"])
    lines = ["# Arm E against a fixed limit, both with the presence penalty", "", f"On the {len(parts['long'])} questions longer than {s.PLAN['edges'][1]:,} tokens E is **{verdict}**"
             f" ({span(leads['E']['long'])} points at the same number of tokens).", "",
             "## Accuracy above the base stopped at the same mean number of tokens, points [95% interval]", "", "| | " + " | ".join(f"{g} ({len(ids)})" for g, ids in parts.items()) + " |", "| --- |" + " ---: |" * len(parts)]
    lines += [f"| {name} | " + " | ".join(span(x) for x in row.values()) + " |" for name, row in leads.items()]
    lines += ["", "## Tokens saved / change of accuracy, against the base with the penalty and no limit", "", "| | " + " | ".join(parts) + " |", "| --- |" + " ---: |" * len(parts)]
    lines += [f"| {name} | " + " | ".join(cell(x) for x in row.values()) + " |" for name, row in result.items()]
    (s.ROOT / "limit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (s.ROOT / "limit.json").write_text(json.dumps({"verdict": verdict, "lead": leads, "result": result}, indent=1))
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("answers", "report"))
    parser.add_argument("--data", type=Path)
    parser.add_argument("--replies", type=Path)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--samples", type=int)
    parser.add_argument("--model")
    a = parser.parse_args()
    return answers(a) if a.what == "answers" else report()


if __name__ == "__main__":
    if main():
        chat.leave()
