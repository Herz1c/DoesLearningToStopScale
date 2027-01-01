"""Do the arms that went on still save anything when the presence penalty is switched on? (SHORT_CHAINS.md, "Added on 2026-12-31", 1.) Processor only.

    python stopping/short_penalty.py            # <root>/penalty.md and penalty.json

The base and the arms of the first round that went on, all with the presence penalty, on the questions of the first round and new seeds.
In multiple choice a finished reply is right if its last stated option is right (the same place, 2.); the strict count stands beside it.
Kept apart from short_report.py, whose text is part of the fingerprint of the first round's finished jobs.
"""

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stopping import short_common as s  # noqa: E402
from stopping import short_report as first  # noqa: E402

ARMS = ("B", "E")           # what first.md let go on; chains/short.py refuses to start if it says otherwise


def without_format(table, found):
    """Multiple choice by the last stated option. Unfinished replies and a second </think> stay wrong, mathematics stays as it is."""
    return {q: [{**r, "correct": bool(r["knows"] and r["finished"] and r["closes"] == 1)} if found[q]["domain"] == "choice" else r for r in rows] for q, rows in table.items()}


def holds(row):
    """The rule, written down before any arm's result was known. row: the arm with the penalty against the base with it. The lower bound is that of all long
    questions, as in the rule of the first round."""
    long, math = row["long"], row["long math"]
    if not long or not math or long["questions"] < s.PLAN["min_long"] or math["questions"] < s.PLAN["min_long_math"]:
        return "too few long questions"
    if long["saved"][0] < 10 or long["saved"][1] <= 0:
        return "no better than a sampling setting: saves too little"
    if long["accuracy"][0] < -3 or math["accuracy"][0] < -3 or long["accuracy"][1] < -8:
        return "no better than a sampling setting: loses too much"
    return "holds"


def main():
    found = json.loads((s.ROOT / "dev.tags.json").read_text())
    new, old = s.ROOT / "penalty", s.ROOT / "first"
    base = first.grades(new / "base.jsonl")
    with_ = {f"{a} + penalty": first.grades(new / f"{a}.jsonl") for a in ARMS}
    plain = {"base": first.grades(old / "base.jsonl"), "brief prompt": first.grades(old / "brief.jsonl"), **{a: first.grades(old / f"{a}.jsonl") for a in s.ARMS}}
    ids = sorted(base)
    for name, table in {**with_, **plain}.items():
        if set(table) != set(ids):
            raise SystemExit(f"{name} was not run on the same questions as the base with the penalty")
    parts, shown = first.groups(found, ids), ("all", "long", "long math", *s.BANDS, "math", "choice", "late")
    result = {}
    for count, view in (("knowledge", lambda t: without_format(t, found)), ("strict", lambda t: t)):
        against = view(base)
        result[count] = {name: {g: first.versus(view(table), against, parts[g]) for g in shown} for name, table in {**with_, **plain}.items()}
    verdict = {a: holds(result["knowledge"][f"{a} + penalty"]) for a in ARMS}
    strict = {a: holds(result["strict"][f"{a} + penalty"]) for a in ARMS}
    shapes = {name: first.shape(table, base) for name, table in {"base + penalty": base, **with_}.items()}
    span = lambda x, sign="", unit="": f"{x[0]:{sign}.1f}{unit} [{x[1]:{sign}.1f}, {x[2]:{sign}.1f}]"  # noqa: E731
    cell = lambda x: "-" if not x else f"{x['saved'][0]:.0f}% [{x['saved'][1]:.0f}, {x['saved'][2]:.0f}] / {span(x['accuracy'], '+')}"  # noqa: E731
    lines = ["# Do the arms hold with the presence penalty?", "", f"Presence penalty {s.PLAN['penalty']}. Hold: **{', '.join(a for a in ARMS if verdict[a] == 'holds') or 'none'}**. One training seed, a screening.", "",
             f"## The rule, on the {len(parts['long'])} questions longer than {s.PLAN['edges'][1]:,} tokens, against the base with the penalty", "",
             "| Arm | saved | accuracy | mathematics alone | | by the strict count |", "| --- | ---: | ---: | ---: | --- | --- |"]
    for a in ARMS:
        long, math = (result["knowledge"][f"{a} + penalty"][g] for g in ("long", "long math"))
        lines.append(f"| {a} | " + (f"{span(long['saved'], unit='%')} | {span(long['accuracy'], '+')} | " if long else "- | - | ") + (f"{span(math['accuracy'], '+')} | " if math else "- | ") + f"{verdict[a]} | {strict[a]} |")
    for count, title in (("knowledge", "multiple choice by the last stated option"), ("strict", "the strict count of the first round")):
        lines += ["", f"## Everything against the base with the penalty: {title}", "", "Tokens saved / change of accuracy in points [95% interval]. Rows without \"+ penalty\" are the replies of the first round.", "",
                  "| | " + " | ".join(f"{g} ({len(parts[g])})" for g in shown) + " |", "| --- |" + " ---: |" * len(shown)]
        lines += [f"| {name} | " + " | ".join(cell(row[g]) for g in shown) + " |" for name, row in result[count].items()]
    lines += ["", "## How the replies end", "", "| | not finished | second </think> | tokens after the first </think> | closing line as asked for, of the right options |", "| --- | ---: | ---: | ---: | ---: |"]
    for name, table in {"base + penalty": base, **with_}.items():
        kept = [r["correct"] for q in parts["choice"] for r, n in zip(table[q], without_format(table, found)[q]) if n["correct"]]
        x = shapes[name]
        lines.append(f"| {name} | {x['unfinished']:.1f}% | {x['twice']:.1f}% | {x['after']} | " + (f"{100 * sum(kept) / len(kept):.1f}% |" if kept else "- |"))
    (s.ROOT / "penalty.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (s.ROOT / "penalty.json").write_text(json.dumps({"verdict": verdict, "strict": strict, "result": result, "shapes": shapes}, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
