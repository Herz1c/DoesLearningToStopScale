"""The registered readings: the replication's gate, the labels, and the verdict. Processor only.

    python stopping/settle_report.py gate            # does our code reproduce Settle on MATH-500?
    python stopping/settle_report.py labels          # what stopping at the first "stop" would cost (no part in the verdict)
    python stopping/settle_report.py ready           # may the study start? (gate passed, lists' SHA-256 registered)
    python stopping/settle_report.py verdict         # first look, 120 long questions
    python stopping/settle_report.py verdict --second    # with the 120 more, final

Everything is averaged within a question first, then over questions; intervals are percentiles of 10,000 bootstrap
draws over questions. Missing replies stop the report: an arm is read whole or not at all.
"""

import argparse
import collections
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stopping import settle_common as c  # noqa: E402
from stopping.settle_generate import forced_path  # noqa: E402
from stopping.settle_grade import grades_path  # noqa: E402

DRAWS = 10_000


def interval(statistic, *columns):
    """statistic(*columns) and its 95% interval; the columns hold one value per question, resampled together."""
    columns = [np.asarray(v, float) for v in columns]
    rng, n, values = np.random.default_rng(0), len(columns[0]), []
    for _ in range(DRAWS // 500):
        index = rng.integers(0, n, (500, n))
        values.append(statistic(*[v[index] for v in columns]))
    low, high = np.percentile(np.concatenate(values), [2.5, 97.5])
    return float(statistic(*columns)), float(low), float(high)


def points(a, b):
    return 100 * (np.mean(a, -1) - np.mean(b, -1))


def saved(a, b):
    return 100 * (1 - np.mean(a, -1) / np.mean(b, -1))


def text(value, unit="pp", sign="+"):
    return f"{value[0]:{sign}.1f} {unit} [{value[1]:{sign}.1f}, {value[2]:{sign}.1f}]"


def arm(paths, questions, expected):
    """question id -> means of one arm's replies (one file per group of samples)."""
    table = collections.defaultdict(list)
    for path in paths:
        for r in c.keyed(c.read_rows(grades_path(path)), path).values():
            if r["id"] in questions:
                table[r["id"]].append(r)
    short = [q for q in questions if len(table[q]) != expected]
    if short:
        raise SystemExit(f"{paths[0]}: {len(short)} of {len(questions)} questions do not have {expected} graded replies (e.g. {short[0]}: {len(table[short[0]])})")
    mean = lambda rows, f: sum(map(f, rows)) / len(rows)  # noqa: E731
    return {q: {"right": mean(t, lambda r: r["correct"]), "tokens": mean(t, lambda r: r["tokens"]),
                "capped": mean(t, lambda r: not r["finished"]), "twice": mean(t, lambda r: r["closes"] > 1)} for q, t in table.items() if q in questions}


def together(arms):
    """The seeds of one method as one arm: averaged within each question."""
    return {q: {k: sum(a[q][k] for a in arms) / len(arms) for k in arms[0][q]} for q in arms[0]}


def column(table, questions, key):
    return [table[q][key] for q in questions]


# ---- the replication -----------------------------------------------------------------------------------------

def forced_accuracy(name, questions):
    """MATH-500 with Settle's forced scoring: a capped reply counts by its 16-token answer, whose tokens count too."""
    path = c.ROOT / "math500" / f"{name}.jsonl"
    forced = c.keyed(c.read_rows(forced_path(path)))
    table = collections.defaultdict(list)
    for key, r in c.keyed(c.read_rows(grades_path(path)), path).items():
        extra = forced.get(key)
        if not r["finished"] and extra is None:
            raise SystemExit(f"{path}: the capped reply {key} has no forced answer")
        q = questions[r["id"]]
        table[r["id"]].append((r["correct"] if extra is None else c.same_answer(q["task"], extra["answer"], q["answer"]),
                               r["tokens"] + (extra["tokens"] if extra else 0)))
    short = [q for q in questions if len(table[q]) != c.PLAN["math500_samples"]]
    if short:
        raise SystemExit(f"{path}: {len(short)} questions are incomplete")
    return {q: {"right": sum(x for x, _ in t) / len(t), "tokens": sum(x for _, x in t) / len(t)} for q, t in table.items()}


def gate():
    questions = {r["id"]: r for r in c.read_rows(c.ROOT / "math500.jsonl")}
    ids = sorted(questions)
    base, ours = forced_accuracy("base", questions), forced_accuracy("rep", questions)
    change = interval(points, column(ours, ids, "right"), column(base, ids, "right"))
    saving = interval(saved, column(ours, ids, "tokens"), column(base, ids, "tokens"))
    passed = 30 <= saving[0] <= 50 and change[0] >= -2.0
    result = {"passed": passed, "saving": saving, "forced_accuracy_change": change,
              "tokens": [float(np.mean(column(t, ids, "tokens"))) for t in (base, ours)],
              "forced_accuracy": [100 * float(np.mean(column(t, ids, "right"))) for t in (base, ours)]}
    (c.ROOT / "gate.json").write_text(json.dumps(result, indent=1))
    print(f"MATH-500, {len(ids)} questions: tokens {result['tokens'][0]:.0f} -> {result['tokens'][1]:.0f}, saved {text(saving, '%')}; "
          f"forced accuracy {result['forced_accuracy'][0]:.2f} -> {result['forced_accuracy'][1]:.2f}, {text(change)}\n"
          f"published: 4,829 -> 2,904, saved 39.9%; -0.50 pp\n"
          f"REPLICATION {'PASSES' if passed else 'FAILS'} (30-50% fewer tokens, at least -2.0 pp)")


def ready(gate_only=False):
    """Stops the chain unless the study may start. A smoke run may always go on."""
    if c.SMOKE:
        return print("smoke run: no gate")
    if not json.loads((c.ROOT / "gate.json").read_text())["passed"]:
        raise SystemExit("the replication did not pass: as registered, the study is not run. Look for faults in the code; at most two repeats.")
    if gate_only:
        return print("gate passed")
    registered = Path("PREREGISTRATION.md").read_text(encoding="utf-8")
    for kind in ("train", "test"):
        if c.digest(c.ROOT / "lists" / f"{kind}.jsonl") not in registered:
            raise SystemExit(f"add the SHA-256 of {c.ROOT}/lists/{kind}.jsonl to PREREGISTRATION.md, commit and push it, then start again")
    print("gate passed, both lists registered")


# ---- labels --------------------------------------------------------------------------------------------------

def labels():
    lines = ["| Chains | Domain | Base thinking | Chains | Stop at | First stop at | Own answer right | Fresh answer there right | Difference |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for kind, own in (("train", c.ROOT / "train" / "replies.jsonl"), ("test", c.ROOT / "test" / "base_a.jsonl")):
        folder = c.ROOT / kind
        grades, fresh = c.keyed(c.read_rows(grades_path(own))), c.keyed(c.read_rows(folder / "fresh.grades.jsonl"))
        groups = collections.defaultdict(list)
        for r in c.read_rows(folder / "labels.jsonl"):
            key = (r["id"], r["sample"])
            if key in grades and key in fresh:
                first = next((cut for cut, y in zip(r["cuts"], r["y"]) if y), r["end"])
                groups[(r["domain"], c.bucket_of(r["end"]))].append((r, first, grades[key]["correct"], fresh[key]["correct"]))
        for (domain, bucket), rows in sorted(groups.items()):
            count, places = len(rows), sum(len(r["y"]) for r, *_ in rows) or 1
            mine, there = 100 * sum(x[2] for x in rows) / count, 100 * sum(x[3] for x in rows) / count
            lines.append(f"| {kind} | {domain} | {bucket} | {count} | {100 * sum(sum(r['y']) for r, *_ in rows) / places:.0f}% | "
                         f"{100 * sum(first for _, first, *_ in rows) / sum(r['end'] for r, *_ in rows):.0f}% of the thinking | {mine:.1f}% | {there:.1f}% | {there - mine:+.1f} pp |")
    (c.ROOT / "labels.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


# ---- the same-question signal --------------------------------------------------------------------------------

def pair_share(points_):
    """AUROC within one question. points_: [(sample, depth, settled, score)]; pairs of a settled and an unsettled
    boundary from two different chains, at most PLAN["near"] tokens apart. None without such a pair."""
    wins = pairs = 0
    settled = [p for p in points_ if p[2]]
    for sample, depth, _, score in (p for p in points_ if not p[2]):
        for other, at, _, value in settled:
            if other != sample and abs(at - depth) <= c.PLAN["near"]:
                pairs += 1
                wins += 1.0 if value > score else 0.5 if value == score else 0.0
    return wins / pairs if pairs else None


def signal(name):
    """question id -> AUROC of log p(</think>) at boundaries of equal depth."""
    settled = {(r["id"], r["sample"]): dict(zip(r["cuts"], r["y"])) for r in c.read_rows(c.ROOT / "test" / "labels.jsonl")}
    places = collections.defaultdict(list)
    for r in c.read_rows(c.ROOT / "test" / "scores" / f"{name}.jsonl"):
        for cut, score in zip(r["cuts"], r["scores"]):
            places[r["id"]].append((r["sample"], cut, settled[(r["id"], r["sample"])][cut], score))
    found = {q: pair_share(p) for q, p in places.items()}
    return {q: v for q, v in found.items() if v is not None}


# ---- the verdict ---------------------------------------------------------------------------------------------

def verdict_of(change, saving, against_cap):
    """Registered order. change and against_cap: (value, low, high) in points; saving in percent."""
    if change[0] <= -5.0 and change[2] < 0:
        return "COLLAPSES"
    if change[1] > -5.0:
        return "HOLDS" if saving >= 10 and against_cap[1] > 0 else "SAFE, NO GAIN"
    return "UNDECIDED"


def verdict(second):
    kinds = ("test", "test2") if second else ("test",)
    questions = {r["id"]: r for kind in kinds for r in c.read_rows(c.ROOT / "lists" / f"{kind}.jsonl")}
    files = lambda name: [c.ROOT / kind / f"{name}.jsonl" for kind in kinds]  # noqa: E731
    base = arm(files("base_a") + files("base_b"), questions, c.PLAN["base_samples"])
    seeds = {f"STATE seed {s}": arm(files(f"s{s}"), questions, c.PLAN["samples"]) for s in c.PLAN["seeds"]}
    cap = arm([c.ROOT / kinds[-1] / "cap.jsonl"], questions, c.PLAN["base_samples"])
    arms = {"STATE": together(list(seeds.values())), "Fixed cap": cap, **seeds}
    if not second:
        arms["ConfSFT"] = arm(files("confsft"), questions, c.PLAN["samples"])
    result, lines = {}, []
    for bucket in c.BUCKETS:
        ids = sorted(q for q, r in questions.items() if r["bucket"] == bucket)
        if not ids:
            continue
        lines += ["", f"**Base thinking {bucket}** ({len(ids)} questions; base {100 * np.mean(column(base, ids, 'right')):.1f}% right, "
                      f"{np.mean(column(base, ids, 'tokens')):.0f} tokens, {100 * np.mean(column(base, ids, 'capped')):.1f}% capped)", "",
                  "| Arm | Accuracy change | Tokens saved | Capped | Second </think> |", "| --- | ---: | ---: | ---: | ---: |"]
        for name, table in arms.items():
            change = interval(points, column(table, ids, "right"), column(base, ids, "right"))
            saving = interval(saved, column(table, ids, "tokens"), column(base, ids, "tokens"))
            result.setdefault(bucket, {})[name] = {"accuracy_change": change, "saving": saving}
            lines.append(f"| {name} | {text(change)} | {text(saving, '%')} | {100 * np.mean(column(table, ids, 'capped')):.1f}% | "
                         f"{100 * np.mean(column(table, ids, 'twice')):.1f}% |")
        against = interval(points, column(arms["STATE"], ids, "right"), column(cap, ids, "right"))
        result[bucket]["STATE against cap"] = against
        lines += ["", f"STATE against the fixed cap: {text(against)}"]
        if bucket == "8-32k":
            for domain in c.DOMAINS:
                mine = [q for q in ids if questions[q]["domain"] == domain]
                if mine:
                    lines.append(f"- {domain} ({len(mine)}, exploratory): {text(interval(points, column(arms['STATE'], mine, 'right'), column(base, mine, 'right')))}, "
                                 f"saved {text(interval(saved, column(arms['STATE'], mine, 'tokens'), column(base, mine, 'tokens')), '%')}")
    if "8-32k" not in result:
        raise SystemExit("no long questions in the list: nothing to judge")
    long = result["8-32k"]
    final = verdict_of(long["STATE"]["accuracy_change"], long["STATE"]["saving"][0], long["STATE against cap"])
    result["verdict"] = final
    lines = [f"# {'Second and final' if second else 'First'} look: {final}"] + lines
    if final == "UNDECIDED":
        lines += ["", "No third look: this stays undecided." if second else "Next: 120 more long questions (stage \"more\"), then one last look."]
    scores = {p.stem: signal(p.stem) for p in sorted((c.ROOT / "test" / "scores").glob("*.jsonl"))}
    seeds_ = [scores[n] for n in scores if n[:1] == "s" and n[1:].isdigit()]
    shown = {"STATE (mean of seeds)": {q: float(np.mean([s[q] for s in seeds_])) for q in seeds_[0]}} if seeds_ and seeds_[0] else {}
    shown.update(scores)
    lines += ["", "**Same-question stop signal**, 8,192-32,768 tokens (a clock alone: about 0.50)", ""]
    for name, table in shown.items():
        if table:
            value = interval(lambda v: np.mean(v, -1), [table[q] for q in sorted(table)])
            result.setdefault("signal", {})[name] = value
            lines.append(f"- {name}: {value[0]:.3f} [{value[1]:.3f}, {value[2]:.3f}], {len(table)} questions")
    if (c.ROOT / kinds[-1] / "cap.budget.json").exists():
        result["budget"] = json.loads((c.ROOT / kinds[-1] / "cap.budget.json").read_text())
        lines += ["", "Budgets of the fixed cap: " + "; ".join(f"{b}: {v['budget']} tokens (mean {v['cap_tokens']:.0f}, STATE {v['state_tokens']:.0f})"
                                                               for b, v in result["budget"].items())]
    name = "second_look" if second else "first_look"
    (c.ROOT / f"{name}.json").write_text(json.dumps(result, indent=1))
    (c.ROOT / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("gate", "labels", "ready", "verdict"))
    parser.add_argument("--second", action="store_true")
    parser.add_argument("--gate-only", action="store_true", help="ready: before the lists exist")
    a = parser.parse_args()
    if a.what == "verdict":
        verdict(a.second)
    elif a.what == "ready":
        ready(a.gate_only)
    else:
        {"gate": gate, "labels": labels}[a.what]()


if __name__ == "__main__":
    main()
