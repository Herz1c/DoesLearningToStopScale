"""The two reports (SHORT_CHAINS.md). Processor only.

    python stopping/short_report.py measure     # <root>/measure.md, dev.tags.json and settings.json, by rules written down before
    python stopping/short_report.py first       # <root>/first.md and first.json: the seven arms against the base, the fixed limits and the brief prompt
"""

import argparse
import collections
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stopping import short_common as s  # noqa: E402
from stopping import settle_common as c, settle_grade  # noqa: E402

DRAWS = 4000


def grades(path):
    """id -> grades of its replies, by sample."""
    table = collections.defaultdict(list)
    for r in sorted(c.read_rows(settle_grade.grades_path(path)), key=lambda r: (r["id"], r["sample"])):
        table[r["id"]].append(r)
    if not table:
        raise SystemExit(f"{path} has no grades")
    return dict(table)


def dev():
    return {r["id"]: r for r in c.read_rows(s.ROOT / "pool" / "dev.jsonl")}


# ---- the measurement ---------------------------------------------------------------------------------------------

def tags(table, domains):
    """What the four measuring replies say of a question. The arms are compared on other replies, so that nothing is chosen and measured on the same ones."""
    found = {}
    for q, rows in table.items():
        right = [r["thinking_tokens"] for r in rows if r["correct"]]
        thinking = sum(r["thinking_tokens"] for r in rows) / len(rows)
        found[q] = {"domain": domains[q], "thinking": round(thinking), "band": s.band_of(thinking), "solved": len(right) / len(rows),
                    "late": bool(right) and min(right) > s.PLAN["late"]}
    return found


def choose_sampling(plain, penalty):
    """The presence penalty of the model card only when the model loops without it: at least a tenth of the replies runs into the limit, and
    the penalty at least halves that. The same first samples are compared."""
    n = s.PLAN["penalty_samples"]
    capped = lambda table: sum(not r["finished"] for rows in table.values() for r in rows[:n]) / sum(len(rows[:n]) for rows in table.values())  # noqa: E731
    without, with_ = capped({q: plain[q] for q in penalty}), capped(penalty)
    return ("penalty" if without >= s.PLAN["loops"] and with_ <= without / 2 else "plain"), without, with_


def choose_limit(table):
    """The smaller training length if enough questions have all their replies inside it, else the larger one."""
    inside = {limit: sum(all(r["finished"] and r["tokens"] <= limit for r in rows) for rows in table.values()) / len(table) for limit in s.PLAN["caps_train"]}
    small, large = s.PLAN["caps_train"]
    return (small if inside[small] >= s.PLAN["share_inside"] else large), inside


def measure():
    questions = dev()
    folder = s.ROOT / "measure"
    plain, penalty = grades(folder / "plain.jsonl"), grades(folder / "penalty.jsonl")
    name, without, with_ = choose_sampling(plain, penalty)
    used = penalty if name == "penalty" else plain
    learn = {q: rows for q, rows in used.items() if questions[q]["domain"] != "code"}
    limit, inside = choose_limit(learn)
    found = tags(used, {q: r["domain"] for q, r in questions.items()})
    (s.ROOT / "dev.tags.json").write_text(json.dumps(found, indent=1))
    lines = ["# How long Qwen3.5-4B thinks", "", f"{len(used)} new questions, limit {s.PLAN['cap_test']:,} tokens. Length: mean thinking tokens of a question's replies.", "",
             "| | " + " | ".join(s.BANDS) + " | right | not finished | median tokens |", "| --- |" + " ---: |" * (len(s.BANDS) + 3)]
    for domain in ("math", "choice", "code"):
        ids = [q for q in found if found[q]["domain"] == domain]
        rows = [r for q in ids for r in used[q]]
        if not rows:
            continue
        count = collections.Counter(found[q]["band"] for q in ids)
        lines.append(f"| {domain} ({len(ids)}) | " + " | ".join(str(count[b]) for b in s.BANDS)
                     + f" | {100 * np.mean([r['correct'] for r in rows]):.0f}% | {100 * np.mean([not r['finished'] for r in rows]):.0f}% | {np.median([r['tokens'] for r in rows]):,.0f} |")
    lines += ["", "| Band | questions | solved at least once | right |", "| --- | ---: | ---: | ---: |"]
    for band in s.BANDS:
        ids = [q for q in found if found[q]["band"] == band]
        lines.append(f"| {band} | {len(ids)} | {sum(found[q]['solved'] > 0 for q in ids)} | {100 * np.mean([found[q]['solved'] for q in ids]) if ids else 0:.0f}% |")
    long = [q for q in learn if found[q]["band"] in s.LONG]
    lines += ["", f"Solved only after {s.PLAN['late']:,} tokens: {sum(found[q]['late'] for q in learn)} mathematics and choice questions. Longer than {s.PLAN['edges'][1]:,} tokens: {len(long)}.", "",
              f"**Sampling: {name}.** Runs into the limit: {100 * without:.0f}% without the presence penalty, {100 * with_:.0f}% with it.", "",
              f"**Training length: {limit:,} tokens.** All replies inside: " + ", ".join(f"{k:,}: {100 * v:.0f}% of the questions" for k, v in inside.items()) + ".", "",
              "| Generated | replies | M tokens | hours | tokens/s |", "| --- | ---: | ---: | ---: | ---: |"]
    for r in c.read_rows(s.ROOT / "speed.jsonl"):
        lines.append(f"| {r['file']} | {r['replies']} | {r['tokens'] / 1e6:.1f} | {r['seconds'] / 3600:.2f} | {r['tokens'] / max(1, r['seconds']):,.0f} |")
    if len(long) < s.PLAN["min_long"]:
        lines += ["", f"**TOO FEW LONG QUESTIONS** ({len(long)}, {s.PLAN['min_long']} are needed): the arms can be compared, but not judged on long reasoning. Harder questions or a larger model first."]
    (s.ROOT / "measure.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    s.SETTINGS.write_text(json.dumps({"sampling": name, "cap_train": limit, "long_questions": len(long), "capped": {"plain": without, "penalty": with_}, "inside": inside}, indent=1))
    print("\n".join(lines))


# ---- the arms ----------------------------------------------------------------------------------------------------

def per_question(table, ids):
    return (np.array([np.mean([r["tokens"] for r in table[q]]) for q in ids]), np.array([np.mean([r["correct"] for r in table[q]]) for q in ids]))


def versus(arm, base, ids, draws=DRAWS):
    """Tokens saved (%, ratio of sums) and change of accuracy (points), each [estimate, low, high]: paired bootstrap over questions."""
    if not ids:
        return None
    (t, a), (t0, a0) = per_question(arm, ids), per_question(base, ids)
    pick = np.random.default_rng(0).integers(0, len(ids), (draws, len(ids)))
    saved, gained = 100 * (1 - t[pick].sum(1) / t0[pick].sum(1)), 100 * (a - a0)[pick].mean(1)
    span = lambda value, drawn: [round(float(x), 2) for x in (value, *np.percentile(drawn, (2.5, 97.5)))]  # noqa: E731
    return {"questions": len(ids), "saved": span(100 * (1 - t.sum() / t0.sum()), saved), "accuracy": span(100 * (a - a0).mean(), gained)}


def shape(table, base):
    """How the replies end, %: unfinished, thinking closed more than once; and the change of accuracy when a second </think> is no fault.
    after: mean tokens after the first </think>, where a model that stops early may go on thinking."""
    rows, right = [r for t in table.values() for r in t], lambda t: float(np.mean([np.mean([r["knows"] and r["finished"] for r in t[q]]) for q in sorted(base)]))
    return {"unfinished": round(100 * float(np.mean([not r["finished"] for r in rows])), 1), "twice": round(100 * float(np.mean([r["closes"] > 1 for r in rows])), 1),
            "lenient": round(100 * (right(table) - right(base)), 2), "after": round(float(np.mean([r["tokens"] - r["thinking_tokens"] for r in rows])))}


def capped(base, cuts, cap, count):
    """The base's first replies with those thinking beyond the limit cut there."""
    return {q: [cuts.get((q, r["sample"], cap), r) for r in rows[:count]] for q, rows in base.items()}


def limit_at(points, tokens):
    """Accuracy of the fixed limits at a mean number of tokens, between the two nearest ones. points: [(tokens, accuracy)]."""
    points = sorted(points)
    return float(np.interp(tokens, [p[0] for p in points], [p[1] for p in points]))


def groups(found, ids):
    long = [q for q in ids if found[q]["band"] in s.LONG]
    return {"all": ids, "math": [q for q in ids if found[q]["domain"] == "math"], "choice": [q for q in ids if found[q]["domain"] == "choice"],
            **{b: [q for q in ids if found[q]["band"] == b] for b in s.BANDS}, "long": long, "long math": [q for q in long if found[q]["domain"] == "math"],
            "late": [q for q in ids if found[q]["late"]]}


def goes_on(row, brief):
    """The rule for the next round, written down before the first arm was trained. row: the arm's comparisons and its lead over the fixed limits."""
    long, math = row["long"], row["long math"]
    if not long or not math or long["questions"] < s.PLAN["min_long"] or math["questions"] < s.PLAN["min_long_math"]:
        return "too few long questions"
    if long["saved"][0] < 10 or long["saved"][1] <= 0:
        return "saves too little on long questions"
    if long["accuracy"][0] < -3 or math["accuracy"][0] < -3 or long["accuracy"][1] < -8:
        return "loses too much on long questions"
    if row["lead"] < 0:
        return "no better than a fixed limit"
    if brief["long"]["saved"][0] >= long["saved"][0] and brief["long"]["accuracy"][0] >= long["accuracy"][0]:
        return "no better than the brief prompt"
    return "goes on"


def first():
    folder = s.ROOT / "first"
    found, base = json.loads((s.ROOT / "dev.tags.json").read_text()), grades(folder / "base.jsonl")
    ids = sorted(base)
    arms = {"brief prompt": grades(folder / "brief.jsonl"), **{a: grades(folder / f"{a}.jsonl") for a in s.ARMS}}
    for name, table in arms.items():
        if set(table) != set(ids):
            raise SystemExit(f"{name} was not run on the same questions as the base")
    parts = groups(found, ids)
    cuts = {(r["id"], r["sample"], r["cap"]): r for r in c.read_rows(folder / "cap.jsonl")}
    few = {q: rows[:s.PLAN["cap_samples"]] for q, rows in base.items()}
    limits = {cap: capped(base, cuts, cap, s.PLAN["cap_samples"]) for cap in s.PLAN["caps"]}
    result = {name: {g: versus(table, base, members) for g, members in parts.items()} for name, table in arms.items()}
    for cap, table in limits.items():
        result[f"limit {cap}"] = {g: versus(table, few, members) for g, members in parts.items()}
    if parts["long"]:
        points = [tuple(float(x.mean()) for x in per_question(t, parts["long"])) for t in (*limits.values(), few)]
        for name, table in arms.items():
            tokens, right = (float(x.mean()) for x in per_question(table, parts["long"]))
            result[name]["lead"] = round(100 * (right - limit_at(points, tokens)), 2)
    shapes = {name: shape(table, base) for name, table in {"base": base, **arms}.items()}
    verdict = {a: goes_on(result[a], result["brief prompt"]) if parts["long"] else "too few long questions" for a in s.ARMS}
    passed = sorted((a for a in s.ARMS if verdict[a] == "goes on"), key=lambda a: -result[a]["lead"])
    chosen, pairs = passed[:2], {"B - A": ("B", "A"), "E - B": ("E", "B"), "C - B": ("C", "B"), "D - C2": ("D", "C2"), "F - B": ("F", "B")}
    contrast = {name: {g: versus(arms[x], arms[y], parts[g]) for g in ("all", "long", "long math")} for name, (x, y) in pairs.items()}
    marks = [t for t in (2048, 4096, 8192, 16384, 32768, 65536) if t < s.PLAN["cap_test"]] + [s.PLAN["cap_test"]]
    done = lambda table, group, t: 100 * float(np.mean([np.mean([r["correct"] and r["tokens"] <= t for r in table[q]]) for q in group]))  # noqa: E731
    curve = {g: {name: [round(done(table, parts[g], t), 1) for t in marks] for name, table in {"base": base, **arms}.items()} for g in ("all", "long", "late") if parts[g]}
    cell = lambda x: "-" if not x else f"{x['saved'][0]:.0f}% / {x['accuracy'][0]:+.1f} [{x['accuracy'][1]:+.1f}, {x['accuracy'][2]:+.1f}]"  # noqa: E731
    shown = ("all", *s.BANDS, "math", "choice", "long math", "late")
    lines = ["# First round: which way of shortening holds on long questions", "", f"Goes on: **{', '.join(chosen) if chosen else 'none'}**. One seed, a screening: no number here is a result about the method.", "",
             "Tokens saved / change of accuracy in points [95% interval], against the base. Bands by the base's thinking on other replies.", "",
             "| | " + " | ".join(f"{g} ({len(parts[g])})" for g in shown) + " |", "| --- |" + " ---: |" * len(shown)]
    lines += [f"| {name} | " + " | ".join(cell(result[name][g]) for g in shown) + " |" for name in result]
    lines += ["", f"## The rule, on the {len(parts['long'])} questions longer than {s.PLAN['edges'][1]:,} tokens", "", "| Arm | saved | accuracy | mathematics alone | against a fixed limit at the same tokens | |", "| --- | ---: | ---: | ---: | ---: | --- |"]
    for a in s.ARMS:
        long, math = result[a]["long"], result[a]["long math"]
        lines.append(f"| {a} | " + (f"{long['saved'][0]:.0f}% [{long['saved'][1]:.0f}, {long['saved'][2]:.0f}] | {long['accuracy'][0]:+.1f} [{long['accuracy'][1]:+.1f}, {long['accuracy'][2]:+.1f}] | " if long else "- | - | ")
                     + (f"{math['accuracy'][0]:+.1f} | " if math else "- | ") + f"{result[a].get('lead', 0):+.1f} | {verdict[a]} |")
    lines += ["", "## Arm against arm", "", "| | " + " | ".join(("all", "long", "long math")) + " |", "| --- | ---: | ---: | ---: |"]
    lines += [f"| {name} | " + " | ".join(cell(x) for x in row.values()) + " |" for name, row in contrast.items()]
    lines += ["", "## How the replies end", "", "| | not finished | second </think> | accuracy if a second </think> were no fault | tokens after the first </think> |", "| --- | ---: | ---: | ---: | ---: |"]
    lines += [f"| {name} | {x['unfinished']:.1f}% | {x['twice']:.1f}% | {x['lenient']:+.1f} | {x['after']} |" for name, x in shapes.items()]
    for g, table in curve.items():
        lines += ["", f"## Right and finished within so many tokens, %: {g}", "", "| | " + " | ".join(f"{t:,}" for t in marks) + " |", "| --- |" + " ---: |" * len(marks)]
        lines += [f"| {name} | " + " | ".join(f"{x:.1f}" for x in row) + " |" for name, row in table.items()]
    (s.ROOT / "first.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (s.ROOT / "first.json").write_text(json.dumps({"goes_on": chosen, "verdict": verdict, "result": result, "contrast": contrast, "shapes": shapes, "curve": curve, "marks": marks,
                                                   "bank": json.loads((s.ROOT / "bank.json").read_text())}, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("measure", "first"))
    {"measure": measure, "first": first}[parser.parse_args().what]()
