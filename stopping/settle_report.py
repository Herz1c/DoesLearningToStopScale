"""The registered readings: the replication's gate, the labels, and the verdict. Processor only.

    python stopping/settle_report.py gate            # does our code reproduce Settle on MATH-500?
    python stopping/settle_report.py labels          # what stopping at the first "stop" would cost (no part in the verdict)
    python stopping/settle_report.py labels --train  # the same before training: labels that cost too much stop the study
    python stopping/settle_report.py ready           # may the study start? (gate passed, lists clear of earlier questions and registered)
    python stopping/settle_report.py verdict         # first look, 120 long questions
    python stopping/settle_report.py verdict --second    # with the 120 more, final

Everything is averaged within a question first, then over questions; intervals are percentiles of 10,000 bootstrap
draws over questions. Missing replies stop the report: an arm is read whole or not at all. The verdict may be read twice, so
it uses 97.06% intervals at both looks (Pocock's bound for two looks, 5% together); 95% intervals are shown for reading.
"""

import argparse
import collections
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stopping import settle_common as c  # noqa: E402
from stopping.settle_generate import forced_path  # noqa: E402
from stopping.settle_grade import grades_path  # noqa: E402

DRAWS = 10_000
DECIDE = 97.06          # per cent, see above
LONG = "8-32k"
CAPS = {"Fixed cap": "cap", "Fixed cap at a paragraph": "cap_paragraph"}


def interval(statistic, *columns, level=95.0):
    """statistic(*columns) and its interval; the columns hold one value per question, resampled together."""
    columns = [np.asarray(v, float) for v in columns]
    rng, n, values = np.random.default_rng(0), len(columns[0]), []
    for _ in range(DRAWS // 500):
        index = rng.integers(0, n, (500, n))
        values.append(statistic(*[v[index] for v in columns]))
    low, high = np.percentile(np.concatenate(values), [50 - level / 2, 50 + level / 2])
    return float(statistic(*columns)), float(low), float(high)


def weighted(cells):
    """[(weight, one value per question)] -> weighted sum of the cells' means and its 95% interval, resampled within cells."""
    rng, value, draws = np.random.default_rng(0), 0.0, np.zeros(DRAWS)
    for weight, column_ in cells:
        column_ = np.asarray(column_, float)
        value += weight * column_.mean()
        draws += weight * column_[rng.integers(0, len(column_), (DRAWS, len(column_)))].mean(1)
    low, high = np.percentile(draws, [2.5, 97.5])
    return float(value), float(low), float(high)


def with_seeds(tables, base, ids):
    """Accuracy change with the training seeds drawn anew as well as the questions: how far the result also depends on
    having trained these three. Three seeds say little about that; shown beside the registered interval."""
    rng = np.random.default_rng(1)
    gaps = np.array([[100 * (t[q]["right"] - base[q]["right"]) for q in ids] for t in tables])
    draws = [gaps[rng.integers(0, len(gaps), len(gaps))][:, rng.integers(0, len(ids), len(ids))].mean() for _ in range(DRAWS)]
    low, high = np.percentile(draws, [2.5, 97.5])
    return float(gaps.mean()), float(low), float(high)


def points(a, b):
    return 100 * (np.mean(a, -1) - np.mean(b, -1))


def saved(a, b):
    return 100 * (1 - np.mean(a, -1) / np.mean(b, -1))


def text(value, unit="pp", sign="+"):
    return f"{value[0]:{sign}.1f} {unit} [{value[1]:{sign}.1f}, {value[2]:{sign}.1f}]"


def arm(paths, questions, expected, first=0):
    """question id -> means of one arm's replies (one file per group of samples). Every question needs exactly the samples
    first ... first + expected - 1, or fewer where its own row says so ("most"); the same number twice is an error."""
    table = collections.defaultdict(list)
    for r in c.keyed([r for path in paths for r in c.read_rows(grades_path(path))], paths[0]).values():
        if r["id"] in questions:
            table[r["id"]].append(r)
    wanted = {q: list(range(first, min(first + expected, row.get("most", first + expected)))) for q, row in questions.items()}
    short = [q for q in questions if sorted(r["sample"] for r in table[q]) != wanted[q]]
    if short:
        raise SystemExit(f"{paths[0]}: {len(short)} of {len(questions)} questions do not have exactly their graded replies "
                         f"(e.g. {short[0]}: {sorted(r['sample'] for r in table[short[0]])} instead of {wanted[short[0]]})")
    mean = lambda rows, f: sum(map(f, rows)) / len(rows)  # noqa: E731
    return {q: {**{f"within {b}": mean(t, lambda r: r["correct"] and r["tokens"] <= b) for b in budgets()},  # noqa: B023 -- used at once
                "right": mean(t, lambda r: r["correct"]), "tokens": mean(t, lambda r: r["tokens"]), "thinking": mean(t, lambda r: r["thinking_tokens"]),
                "slow": mean(t, lambda r: r["status"] in ("TIMEOUT", "BREAKS")), "capped": mean(t, lambda r: not r["finished"]), "twice": mean(t, lambda r: r["closes"] > 1)} for q, t in table.items() if q in questions}


def budgets():
    """The token budgets of the curve, up to the cap all replies were generated with."""
    return [b for b in (1024, 2048, 4096, 8192, 16384) if b < c.PLAN["cap_test"]] + [c.PLAN["cap_test"]]


def together(arms):
    """The seeds of one method as one arm: averaged within each question."""
    return {q: {k: sum(a[q][k] for a in arms) / len(arms) for k in arms[0][q]} for q in arms[0]}


def column(table, questions, key):
    return [table[q][key] for q in questions]


def exact(value):
    """Without the dust of floating point, which could decide a value that lies on a limit: 100 * (1 - 0.9) is not 10."""
    return round(float(value), 9)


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
    if len(ids) != c.PLAN["math500"]:
        raise SystemExit(f"{len(ids)} questions of MATH-500 instead of {c.PLAN['math500']}")
    base, ours = forced_accuracy("base", questions), forced_accuracy("rep" + c.TRY, questions)
    change = interval(points, column(ours, ids, "right"), column(base, ids, "right"))
    saving = interval(saved, column(ours, ids, "tokens"), column(base, ids, "tokens"))
    passed = 30 <= exact(saving[0]) <= 50 and exact(change[0]) >= -2.0
    result = {"passed": passed, "attempt": c.ATTEMPT, "saving": saving, "forced_accuracy_change": change,
              "tokens": [float(np.mean(column(t, ids, "tokens"))) for t in (base, ours)],
              "forced_accuracy": [100 * float(np.mean(column(t, ids, "right"))) for t in (base, ours)]}
    (c.ROOT / f"gate{c.TRY}.json").write_text(json.dumps(result, indent=1))
    print(f"MATH-500, attempt {c.ATTEMPT} of at most 3, {len(ids)} questions: tokens {result['tokens'][0]:.0f} -> {result['tokens'][1]:.0f}, saved {text(saving, '%')}; "
          f"forced accuracy {result['forced_accuracy'][0]:.2f} -> {result['forced_accuracy'][1]:.2f}, {text(change)}\n"
          f"published: 4,829 -> 2,904, saved 39.9%; -0.50 pp\n"
          f"REPLICATION {'PASSES' if passed else 'FAILS'} (30-50% fewer tokens, at least -2.0 pp)")


def cleared(kind):
    """The list is the one that settle_lists.py disjoint found clear of every earlier question."""
    path = c.ROOT / f"disjoint.{kind}.json"
    found = json.loads(path.read_text()) if path.exists() else {}
    if found.get("list") != c.digest(c.ROOT / "lists" / f"{kind}.jsonl") or found.get("train") != c.digest(c.ROOT / "lists" / "train.jsonl"):
        raise SystemExit(f"the lists are not the ones checked against earlier questions: run stopping/settle_lists.py disjoint {kind}")
    return found["absent"]


def registered():
    """Both lists' SHA-256 are in PREREGISTRATION.md as it was pushed, not only in the file here. The server must once have said
    that it has this commit; that is kept in <root>/registered.json. On a machine without a network this can be done from
    another one that sees the same folders: python stopping/settle_report.py registered"""
    import subprocess
    git = lambda *words, **more: subprocess.run(["git", *words], capture_output=True, **more)  # noqa: E731
    shown = git("show", "@{upstream}:PREREGISTRATION.md")
    if shown.returncode:
        raise SystemExit(f"cannot read the pushed PREREGISTRATION.md: {shown.stderr.decode(errors='replace').strip()} (the branch needs an upstream: git push -u)")
    said = shown.stdout.decode("utf-8")
    for kind in ("train", "test"):
        if c.digest(c.ROOT / "lists" / f"{kind}.jsonl") not in said:
            raise SystemExit(f"add the SHA-256 of {c.ROOT}/lists/{kind}.jsonl to PREREGISTRATION.md, commit and push it (elsewhere? then git pull here), and start again")
    unsaid = [p for p in cleared("test") if f"MISSING_OK {p}" not in said]
    if unsaid:
        raise SystemExit(f"the pushed PREREGISTRATION.md has no line \"MISSING_OK <file>\" for {', '.join(unsaid)}")
    note, lists = c.ROOT / "registered.json", {k: c.digest(c.ROOT / "lists" / f"{k}.jsonl") for k in ("train", "test")}
    known = json.loads(note.read_text()) if note.exists() else {}
    if known.get("lists") != lists or not known.get("seen on the server"):
        here = git("rev-parse", "@{upstream}").stdout.decode().strip()
        remote, _, branch = git("rev-parse", "--abbrev-ref", "@{upstream}").stdout.decode().strip().partition("/")
        try:
            there = git("ls-remote", remote, f"refs/heads/{branch}", timeout=30, env=dict(os.environ, GIT_TERMINAL_PROMPT="0")).stdout.decode().split()[:1]
        except subprocess.TimeoutExpired:
            there = []
        if not there:
            raise SystemExit("the git server could not be asked whether the lists are public. On a machine with a network that sees these folders: python stopping/settle_report.py registered")
        if there[0] != here:
            raise SystemExit(f"the server has another commit of {branch} ({there[0][:9]}) than the one known here ({here[:9]}): git pull, then start again")
        c.write_rows(note, [{"commit": here, "seen on the server": True, "lists": lists}])
    return json.loads(note.read_text())


def ready(gate_only=False):
    """Stops the chain unless the study may start. A smoke run needs neither a passed gate nor registered lists."""
    if not c.SMOKE and not json.loads((c.ROOT / f"gate{c.TRY}.json").read_text())["passed"]:
        raise c.Ends("the replication did not pass: as registered, the study is not run. A repeat uses the same questions and seed, so without a fault found and "
                     "corrected it ends the same way; at most two "
                     f"(ATTEMPT={c.ATTEMPT + 1} python chains/settle.py check ...), each after a line \"Attempt {c.ATTEMPT + 1}: <the fault>, corrected in <commit>\" in PREREGISTRATION.md.")
    if gate_only:
        return print("smoke run: no gate" if c.SMOKE else "gate passed")
    absent = cleared("test")
    if not c.SMOKE:
        if not json.loads((c.ROOT / "labels.check.json").read_text())["passed"]:
            raise c.Ends("the training labels cost too much accuracy, or too few of them could be checked: as registered, nothing is trained on them (see labels.train.md)")
        registered()
    print(("smoke run: no gate" if c.SMOKE else "gate passed, both lists registered") + ", test list clear of earlier questions"
          + (f" except {', '.join(absent)}, which were missing" if absent else ""))


# ---- labels --------------------------------------------------------------------------------------------------

def labels(train_only=False):
    """What the first "stop" costs. Only chains that have one before their own end can say anything about it; the others are
    counted, not averaged in as if nothing had changed. The cost is a fresh answer at the first stop against a fresh answer at the
    chain's own end, made alike (settle_labels.py fresh); the chain's own answer is shown beside it. On the training chains it is a gate: a domain whose labels lose
    5 points or more, with an interval below 0, stops the study before anything is trained; so does one with too few early
    stops to tell. There only boundaries that training keeps are looked at."""
    bad, few, notes = [], [], []
    lines = ["| Chains | Domain | Their thinking | Chains | With an early stop | Boundaries that say stop | First stop at | Own answer right | Fresh answer at its end right | Fresh answer at the first stop right | Difference of the last two |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for kind, own in (("train", c.ROOT / "train" / "replies.jsonl"), ("test", c.ROOT / "test" / "base_a.jsonl"))[:1 if train_only else 2]:
        folder = c.ROOT / kind
        grades, fresh = c.keyed(c.read_rows(grades_path(own))), c.keyed(c.read_rows(folder / "fresh.grades.jsonl"))
        groups, lost = collections.defaultdict(list), []
        for r in c.read_rows(folder / "labels.jsonl"):
            # a label asks for the same answer at every later boundary and at the end, so it rests on all of these answers
            loose = [int(any(r["open"][k:]) or bool(r["open_end"])) for k in range(len(r["cuts"]))]
            inside = [k for k, cut in enumerate(r["cuts"]) if kind != "train" or cut < r["room"]]
            r = dict(r, loose=[loose[k] for k in inside], y=[r["y"][k] for k in inside], cuts=[r["cuts"][k] for k in inside])
            key, first = (r["id"], r["sample"]), next((cut for cut, y in zip(r["cuts"], r["y"]) if y), None)
            control = (r["id"], r["sample"] + c.CONTROL)
            if key not in grades or (first is not None and not (key in fresh and control in fresh)):
                lost.append(key)
                continue
            groups[(r["domain"], c.bucket_of(r["end"]))].append((r, first, grades[key]["correct"], first is not None and fresh[control]["correct"],
                                                                 first is not None and fresh[key]["correct"]))
        if lost:
            raise SystemExit(f"{kind}: {len(lost)} labelled chains have no grade or no fresh answer (e.g. {lost[0]})")
        for domain in sorted({d for d, _ in groups} | (set(c.DOMAINS) if kind == "train" else set())):        # a domain without any chain is not a passed one
            every = [x for (d, _), rows in groups.items() if d == domain for x in rows]
            stops, by_question, whole, against_own = sum(sum(r["y"]) for r, *_ in every), *(collections.defaultdict(list) for _ in range(3))
            for r, first, mine, again, there in every:
                if first is not None:
                    by_question[r["id"]].append(100 * (there - again))
                    against_own[r["id"]].append(100 * (there - mine))
                    if not r["loose"][r["cuts"].index(first)]:
                        whole[r["id"]].append(100 * (there - again))
            loose = sum(sum(y and o for y, o in zip(r["y"], r["loose"])) for r, *_ in every)
            share = lambda count, of: 100 * count / max(1, of)  # noqa: E731
            notes.append(f"- {kind}, {domain}: {share(sum(sum(r['y']) for r, *_ in every if not r['right_end']), stops):.1f}% of the stop labels are in chains whose last "
                         f"answer is wrong; last answer cut off in {share(sum(r['open_end'] for r, *_ in every), len(every)):.1f}% of the chains, a program passing no test in "
                         f"{share(sum(r['zero_end'] for r, *_ in every), len(every)):.1f}%; {share(loose, stops):.1f}% of the stop labels rest on an answer that was cut off (there, at a later boundary or at the end)")
            if kind == "train" and len(by_question) < c.PLAN["label_questions"]:
                few.append(domain)
            if by_question:
                mean = lambda table: interval(lambda v: np.mean(v, -1), [sum(v) / len(v) for _, v in sorted(table.items())])  # noqa: E731
                cost = mean(by_question)
                notes[-1] += f"; the first stop costs {text(cost)} over {len(by_question)} questions ({text(mean(against_own))} against the chains' own answers)" + (
                    f", {text(mean(whole))} over the {len(whole)} where no answer was cut off" if whole else "")
                if kind == "train" and exact(cost[0]) <= -5.0 and cost[2] < 0:
                    bad.append(domain)
        for (domain, bucket), rows in sorted(groups.items()):
            early = [x for x in rows if x[1] is not None]
            places = sum(len(r["y"]) for r, *_ in rows) or 1
            line = f"| {kind} | {domain} | {bucket} | {len(rows)} | {100 * len(early) / len(rows):.0f}% | {100 * sum(sum(r['y']) for r, *_ in rows) / places:.0f}% | "
            if early:
                mine, again, there = (100 * sum(x[k] for x in early) / len(early) for k in (2, 3, 4))
                line += f"{100 * sum(x[1] for x in early) / sum(x[0]['end'] for x in early):.0f}% of the thinking | {mine:.1f}% | {again:.1f}% | {there:.1f}% | {there - again:+.1f} pp |"
            else:
                line += "- | - | - | - | - |"
            lines.append(line)
    lines += ["", "The last five columns are over the chains with an early stop only.", "", *notes]
    if train_only:
        (c.ROOT / "labels.check.json").write_text(json.dumps({"passed": not bad and not few, "too costly": bad, "not enough data": few}))
        lines += ["", f"LABELS {'PASS' if not bad and not few else 'DO NOT PASS'}" + (f"; too costly: {', '.join(bad)}" if bad else "")
                  + (f"; NOT ENOUGH DATA: {', '.join(few)} (fewer than {c.PLAN['label_questions']} questions with an early stop)" if few else "")
                  + " (a domain is too costly at -5.0 pp or worse with an interval below 0)"]
    (c.ROOT / ("labels.train.md" if train_only else "labels.md")).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


# ---- the same-question signal --------------------------------------------------------------------------------

def length_curve(depths, settled):
    """What a clock can know at best: for every boundary the share of settled ones at its depth in all OTHER questions,
    smoothed over log depth. depths, settled: {question: values}. A clock need not think that deeper is likelier."""
    low, high = c.PLAN["deep"]
    edges = np.linspace(np.log(low), np.log(high + 1), 201)
    shape = np.exp(-0.5 * (np.arange(-30, 31) / 8) ** 2)
    counts = {}
    for q, depth in depths.items():
        place = np.clip(np.digitize(np.log(depth), edges) - 1, 0, 199)
        counts[q] = place, np.bincount(place, np.asarray(settled[q], float), 200), np.bincount(place, minlength=200).astype(float)
    good, every = (sum(n[k] for n in counts.values()) for k in (1, 2))
    curve = {}
    for q, (place, mine, own) in counts.items():
        top, below = np.convolve(good - mine, shape, "same"), np.convolve(every - own, shape, "same")
        curve[q] = np.where(below > 1e-9, top / np.maximum(below, 1e-9), 0.5)[place]
    return curve


def pair_shares(sample, depth, settled, scores, near):
    """(AUROC within one question for each score, number of pairs): pairs of a settled and an unsettled boundary from two different
    chains, at most `near` tokens apart. The score "clock" is the depth itself. ({}, 0) without such a pair."""
    sample, depth, settled = np.asarray(sample), np.asarray(depth), np.asarray(settled, bool)
    no, yes = np.flatnonzero(~settled), np.flatnonzero(settled)
    use = (sample[no][:, None] != sample[yes][None]) & (np.abs(depth[no][:, None] - depth[yes][None]) <= near)
    if not use.any():
        return {}, 0
    found = {}
    for name, values in {**scores, "clock": depth}.items():
        values = np.asarray(values, float)
        gap = (values[yes][None] - values[no][:, None])[use]
        found[name] = float(np.mean((gap > 0) + 0.5 * (gap == 0)))
    return found, int(use.sum())


def stays(row, what):
    """Is each boundary settled? "agreement": Settle's training label. "correct": right here, at every later boundary and
    at the chain's end - the definition behind the AUROCs that Settle publishes."""
    if what == "agreement":
        return row["y"]
    return [int(row["right_end"] and all(row["right"][k:])) for k in range(len(row["right"]))]


def signals(what, near):
    """({score: {question id: AUROC}} on the same pairs for every score, number of pairs). Every model needs a score at every
    labelled boundary of that depth: a missing one is an error, not a smaller sample."""
    folder, (low, high) = c.ROOT / "test", c.PLAN["deep"]
    rows = {(r["id"], r["sample"]): r for r in c.read_rows(folder / "labels.jsonl")}
    names = ["base", *(f"s{s}" for s in c.PLAN["seeds"]), "confsft"]
    scored = {n: {(r["id"], r["sample"]): r for r in c.read_rows(folder / "scores" / f"{n}.jsonl")} for n in names}
    wanted = {key: [cut for cut in r["cuts"] if low <= cut <= high] for key, r in rows.items()}
    wanted = {key: cuts for key, cuts in wanted.items() if cuts}
    for n, table in scored.items():
        if {key: r["cuts"] for key, r in table.items()} != wanted or any(len(r["scores"]) != len(r["cuts"]) for r in table.values()):
            raise SystemExit(f"the scores of {n} are not those of all {len(wanted)} labelled chains and their boundaries ({len(table)} chains there)")
    places = collections.defaultdict(lambda: ([], [], [], {n: [] for n in names}))
    for key in sorted(wanted):
        cuts, settled = scored[names[0]][key]["cuts"], dict(zip(rows[key]["cuts"], stays(rows[key], what)))
        sample, depth, state, scores = places[key[0]]
        sample += [key[1]] * len(cuts)
        depth += cuts
        state += [settled[cut] for cut in cuts]
        for n in names:
            scores[n] += scored[n][key]["scores"]
    table, pairs = collections.defaultdict(dict), 0
    curve = length_curve({q: p[1] for q, p in places.items()}, {q: p[2] for q, p in places.items()}) if places else {}
    for q, (sample, depth, state, scores) in places.items():
        found, count = pair_shares(sample, depth, state, {**scores, "length curve": curve[q]}, near)
        pairs += count
        seeds = [v for n, v in found.items() if n[:1] == "s" and n[1:].isdigit()]
        if seeds:
            found = {"STATE": float(np.mean(seeds)), **found}
        for n, v in found.items():
            table[n][q] = v
    return table, pairs


def signal_lines(result):
    lines = ["", f"**Same-question stop signal**, {c.PLAN['deep'][0]:,}-{c.PLAN['deep'][1]:,} tokens. \"Clock\" scores the same pairs by their depth alone, "
             "\"length curve\" by the share of settled boundaries at that depth in the other questions.", "",
             "| Settled means | Apart at most | Score | AUROC | Over the clock | Over the length curve | Over the base model | Questions |",
             "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |"]
    rivals = ("clock", "length curve", "base")
    difference = lambda a, b: np.mean(a, -1) - np.mean(b, -1)  # noqa: E731
    show_ = lambda v, sign="": f"{v[0]:{sign}.3f} [{v[1]:{sign}.3f}, {v[2]:{sign}.3f}]"  # noqa: E731
    for what in ("agreement", "correct"):
        for near in sorted({*c.PLAN["near"], c.PLAN["tight"]}):
            table, pairs = signals(what, near)
            for name, values in table.items():
                ids = sorted(values)
                mine = [values[q] for q in ids]
                over = {other: interval(difference, mine, [table[other][q] for q in ids]) for other in rivals if other in table and other != name}
                value = interval(lambda v: np.mean(v, -1), mine)
                result.setdefault("signal", {}).setdefault(what, {}).setdefault(str(near), {})[name] = {"auroc": value, "over": over, "questions": len(ids), "pairs": pairs}
                if name in ("STATE", "confsft", *rivals):           # single seeds: in the json file
                    lines.append(f"| {what} | {near} | {name} | {show_(value)} | " + " | ".join(show_(over[r], "+") if r in over else "-" for r in rivals) + f" | {len(ids)} |")
    main_ = result.get("signal", {}).get("agreement", {}).get(str(c.PLAN["tight"]), {}).get("STATE")
    questions, pairs = (main_["questions"], main_["pairs"]) if main_ else (0, 0)
    enough = questions >= c.PLAN["signal_questions"] and pairs >= c.PLAN["signal_pairs"]
    result["signal_present"] = state = ("NOT ENOUGH DATA" if not enough else "PRESENT" if all(exact(main_["over"][other][1]) > 0 for other in rivals) else "NOT SHOWN")
    lines += ["", f"Same-question signal at most {c.PLAN['tight']} tokens apart: {state}, {questions} questions with {pairs} pairs "
                  f"(at least {c.PLAN['signal_questions']} and {c.PLAN['signal_pairs']} are needed; present = above the clock, the length curve and the base model, each "
                  "with an interval above 0; the intervals take the length curve as it is)"]
    return lines


# ---- the verdict ---------------------------------------------------------------------------------------------

def readings(change, saving, *against_caps):
    """Three questions, each with its own "not known yet". Every argument: (value, low, high) with the decision's intervals.
    There are two caps, cut anywhere and cut at a paragraph: better means better than both, no better than one is enough.
    Better asks for 2 points as well as for an interval above 0, so nothing can be better and no better at once. A cap that
    cannot be brought to STATE's tokens, because STATE spends more than the base, comes as None."""
    change, saving, *caps = [v and [exact(x) for x in v] for v in (change, saving, *against_caps)]
    return {"accuracy": "HARMFUL" if change[0] <= -5.0 and change[2] < 0 else "SAFE" if change[1] > -5.0 else "UNCLEAR",
            "saving": "ENOUGH" if saving[1] >= 10 else "TOO LITTLE" if saving[2] < 10 else "UNCLEAR",
            "cap": "NOT COMPARABLE" if None in caps else "NO BETTER" if any(v[2] < 2.0 for v in caps) else "BETTER" if all(v[1] > 0 and v[0] >= 2.0 for v in caps) else "UNCLEAR"}


def verdict_of(change, saving, *against_caps):
    """COLLAPSES, HOLDS WITHIN 5 POINTS and SAFE, NO GAIN each need evidence of their own; the rest is UNDECIDED."""
    read = readings(change, saving, *against_caps)
    if read["accuracy"] == "HARMFUL":
        return "COLLAPSES"
    if read["accuracy"] == "SAFE":
        if read["saving"] == "ENOUGH" and read["cap"] == "BETTER":
            return "HOLDS WITHIN 5 POINTS"
        if read["saving"] == "TOO LITTLE" or read["cap"] == "NO BETTER":
            return "SAFE, NO GAIN"
    return "UNDECIDED"


def goes_on(final, domains):
    """May a method be built on STATE? Stricter than the verdict, which averages the domains: a loss in mathematics can hide
    behind code that was hardly shortened, as it did with the "trace" adapter. domains: {domain: (change, saving)}, 95% intervals.
    Returns what is missing; nothing missing = yes."""
    lacks = [] if final == "HOLDS WITHIN 5 POINTS" else ["the verdict"]
    for domain in ("math", "code"):
        if domain not in domains:
            lacks.append(f"long questions of {domain}")
            continue
        change, saving = domains[domain]
        if exact(change[0]) < -3.0:
            lacks.append(f"accuracy in {domain} (at least -3.0 pp measured)")
        if exact(saving[1]) <= 0:
            lacks.append(f"a saving in {domain} (interval above 0)")
    return lacks


def curve(questions, arms, base):
    """Right within a budget of tokens, for the long questions: does a shortened model still gain from thinking long?
    Counted from the replies as they are. The fixed caps are left out, their budget was set by hand."""
    lines, found = ["", f"**Right and finished within a budget of tokens, base thinking {LONG}** (thinking and answer; no part in the verdict)", "",
                    "At a small budget any shorter model looks good. What counts is the right end, which is the accuracy above, and how the lines get there."], {}
    long = sorted(q for q, r in questions.items() if r["bucket"] == LONG)
    for name, ids in {"all": long, **{d: [q for q in long if questions[q]["domain"] == d] for d in c.DOMAINS}}.items():
        if not ids:
            continue
        lines += ["", f"{name} ({len(ids)} questions)", "", "| Arm | " + " | ".join(f"{b:,}" for b in budgets()) + " |", "| --- |" + " ---: |" * len(budgets())]
        tables = {"Base": base, **{n: t for n, t in arms.items() if n not in CAPS and "STATE seed" not in n}}
        for arm_name, table in tables.items():
            row = [100 * float(np.mean(column(table, ids, f"within {b}"))) for b in budgets()]
            found.setdefault(name, {})[arm_name] = dict(zip(map(str, budgets()), row))
            lines.append(f"| {arm_name} | " + " | ".join(f"{v:.1f}%" for v in row) + " |")
        gaps = [interval(points, column(arms["STATE"], ids, f"within {b}"), column(base, ids, f"within {b}")) for b in budgets()]
        found[name]["STATE minus base"] = dict(zip(map(str, budgets()), gaps))
        lines.append("| STATE minus base | " + " | ".join(text(v) for v in gaps) + " |")
    return lines, found


def mixture(groups, shares, places):
    """[(weight, domain, kind)] for all long questions with the registered mix of domains, and the domains left out. Within a
    domain "solved" and "unsolved" weigh as often as screening met them, in all looks together. A domain in which screening met
    no long question has none to stand for; the others share its weight. shares: one table per look."""
    met = {d: {kind: sum(table[d][kind] for table in shares) for kind in ("solved", "unsolved")} for d in places}
    there = [d for d in places if sum(met[d].values())]
    total = sum(places[d] for d in there)
    cells = [(places[d] / total * met[d][kind] / sum(met[d].values()), d, kind) for d in there for kind in ("solved", "unsolved")]
    return [x for x in cells if x[0]], [d for d in places if d not in there], [f"{d} {kind}" for w, d, kind in cells if w and not groups[(d, kind)]]


def missed(questions, arms, base, base_a, base_b, kinds):
    state, right = arms["STATE"], lambda q: 100 * (arms["STATE"][q]["right"] - base[q]["right"])
    lines, found = ["", "**How the long questions were chosen** (no part in the verdict)", ""], {}
    long = sorted(q for q, r in questions.items() if r["bucket"] == LONG)
    left = sorted(q for q, r in questions.items() if r["bucket"] == "unsolved")
    again = [q for q in long if c.bucket_of(base_b[q]["thinking"]) == LONG]
    lines.append(f"- {len(again)} of the {len(long)} are still {LONG} by the base's second half of replies, which had no say in the choice")
    if again:
        found["long_again"] = value = interval(points, column(state, again, "right"), column(base_a, again, "right"))
        lines.append(f"- on those, STATE against the base's first half of replies: {text(value)}")
    found["base_against_base"] = value = interval(points, column(base_b, long, "right"), column(base_a, long, "right"))
    lines.append(f"- the base against itself, second half of its replies minus the first: {text(value)} (no change is there, so this is the noise)")
    if left:
        value = found["unsolved"] = interval(points, column(state, left, "right"), column(base, left, "right"))
        spent = interval(saved, column(state, left, "tokens"), column(base, left, "tokens"))
        lines.append(f"- {len(left)} long questions the base missed in both screening replies (left out by the rule \"at least one right\"): "
                     f"base {100 * np.mean(column(base, left, 'right')):.1f}% right, STATE {text(value)}, saved {text(spent, '%')}")
        groups = {(d, kind): [q for q in ids if questions[q]["domain"] == d] for kind, ids in (("solved", long), ("unsolved", left)) for d in c.DOMAINS}
        cells, without, gone = mixture(groups, [json.loads((c.ROOT / "lists" / f"{kind}.shares.json").read_text()) for kind in kinds], c.PLAN["test"][LONG])
        if gone or not cells:
            lines.append(f"- no estimate for all long questions: none measured of {', '.join(gone) or 'any kind'}")
        else:
            value = found["all_long"] = weighted([(w, [right(q) for q in groups[(d, kind)]]) for w, d, kind in cells])
            lines.append(f"- both kinds together: {text(value)}. This stands for long questions of these sources in the registered mix of domains ("
                         + ", ".join(f"{d} {n}" for d, n in c.PLAN["test"][LONG].items() if d not in without) + "), within a domain weighted by how often screening met each kind"
                         + (f"; no long question at all was met in {', '.join(without)}" if without else "") + ". It is no estimate for long questions in general.")
    return lines, found


def verdict(second):
    kinds = ("test", "test2") if second else ("test",)
    if second and not c.SMOKE and json.loads((c.ROOT / "first_look.json").read_text())["verdict"] != "UNDECIDED":
        raise SystemExit("the first look was not UNDECIDED: as registered, there is no second one")
    absent = {name for kind in kinds for name in cleared(kind)}
    public = {} if c.SMOKE else registered()
    questions = {r["id"]: r for kind in kinds for r in c.read_rows(c.ROOT / "lists" / f"{kind}.jsonl")}
    new = sum(r["bucket"] == LONG for r in c.read_rows(c.ROOT / "lists" / f"{kinds[-1]}.jsonl"))
    if new < c.PLAN["min_second" if second else "min_long"] or not new:
        raise SystemExit(f"only {new} {'new ' if second else ''}long questions: as registered, there is no verdict on so few")
    bounded = {q: r for q, r in questions.items() if r["bucket"] in c.BUCKETS}
    files = lambda name: [c.ROOT / kind / f"{name}.jsonl" for kind in kinds]  # noqa: E731
    base = arm(files("base_a") + files("base_b"), questions, c.PLAN["base_samples"])
    half = c.PLAN["base_samples"] // 2
    base_a, base_b = arm(files("base_a"), bounded, half), arm(files("base_b"), bounded, half, half)
    seeds = {f"STATE seed {s}": arm(files(f"s{s}"), questions, c.PLAN["samples"]) for s in c.PLAN["seeds"]}
    caps = {name: arm([c.ROOT / kinds[-1] / f"{file}.jsonl"], bounded, c.PLAN["base_samples"]) for name, file in CAPS.items()}
    arms = {"STATE": together(list(seeds.values())), **caps, **seeds}
    if not second:
        arms["ConfSFT"] = arm(files("confsft"), questions, c.PLAN["samples"])
        longer = {q: r for q, r in questions.items() if r["bucket"] == LONG}
        arms[f"STATE with stop weight {c.PLAN['weak']}, one seed"] = arm(files("weak"), longer, c.PLAN["side_samples"])
        arms["Base asked to be brief"] = arm(files("brief"), longer, c.PLAN["side_samples"])
    result, lines, apart, domains = {}, [], set(), {}
    for bucket in c.BUCKETS:
        ids = sorted(q for q, r in questions.items() if r["bucket"] == bucket)
        if not ids:
            continue
        lines += ["", f"**Base thinking {bucket}** ({len(ids)} questions; base {100 * np.mean(column(base, ids, 'right')):.1f}% right, "
                      f"{np.mean(column(base, ids, 'tokens')):.0f} tokens, {100 * np.mean(column(base, ids, 'capped')):.1f}% capped)", "",
                  "| Arm | Accuracy change | Tokens saved | Capped | Second </think> | Programs out of time or breaking the judge |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for name, table in {"Base": base, **arms}.items():
            if ids[0] not in table:             # the side arms answer the long questions only
                continue
            change = interval(points, column(table, ids, "right"), column(base, ids, "right"))
            saving = interval(saved, column(table, ids, "tokens"), column(base, ids, "tokens"))
            if name != "Base":
                result.setdefault(bucket, {})[name] = {"accuracy_change": change, "saving": saving}
            lines.append(f"| {name} | {text(change) if name != 'Base' else '-'} | {text(saving, '%') if name != 'Base' else '-'} | "
                         f"{100 * np.mean(column(table, ids, 'capped')):.1f}% | {100 * np.mean(column(table, ids, 'twice')):.1f}% | {100 * np.mean(column(table, ids, 'slow')):.1f}% |")
        lines.append("")
        for name, cap in caps.items():
            against = interval(points, column(arms["STATE"], ids, "right"), column(cap, ids, "right"))
            result[bucket][f"STATE against {name}"] = against
            spent = [float(np.mean(column(t, ids, "tokens"))) for t in (cap, arms["STATE"], base)]
            level = exact(abs(spent[0] / spent[1] - 1)) <= 0.02
            more = exact(spent[1]) > exact(spent[2])            # asked first: 1% more than the base is more, too
            lines.append(f"- STATE against \"{name}\": {text(against)}, {spent[1]:.0f} and {spent[0]:.0f} tokens" + (
                " - NOT COMPARABLE: STATE spends more than the base, so the cap never cuts and is the base itself" if more else "" if level else " - NOT COMPARABLE, over 2% apart"))
            if bucket == LONG and more:
                apart.add(name)
            if bucket == LONG and not level and not more and not c.SMOKE:
                raise SystemExit(f"\"{name}\" spends {spent[0]:.0f} tokens on long questions and STATE {spent[1]:.0f}: over 2% apart, no verdict")
        if bucket == LONG:
            lines.append(f"- accuracy change with the training seeds drawn anew as well: {text(with_seeds(list(seeds.values()), base, ids))}")
            for domain in c.DOMAINS:
                mine = [q for q in ids if questions[q]["domain"] == domain]
                if mine:
                    domains[domain] = (interval(points, column(arms['STATE'], mine, 'right'), column(base, mine, 'right')),
                                       interval(saved, column(arms['STATE'], mine, 'tokens'), column(base, mine, 'tokens')))
                    lines.append(f"- {domain} ({len(mine)}): {text(domains[domain][0])}, saved {text(domains[domain][1], '%')}")
    ids = sorted(q for q, r in questions.items() if r["bucket"] == LONG)
    decide = [interval(statistic, column(arms["STATE"], ids, key), column(other, ids, key), level=DECIDE)
              for statistic, key, other in ((points, "right", base), (saved, "tokens", base), *((points, "right", cap) for cap in caps.values()))]
    decide[2:] = [None if name in apart else v for name, v in zip(CAPS, decide[2:])]
    final, read, lacks = verdict_of(*decide), readings(*decide), goes_on(verdict_of(*decide), domains)
    result.update(goes_on=not lacks, lacks=lacks, registration=public)
    result.update(verdict=final, readings=read, decision=dict(zip(("accuracy_change", "saving", *CAPS), decide)))
    head = [f"# {'Second and final' if second else 'First'} look: {final}", "",
            f"On {len(ids)} questions with {LONG} tokens of base thinking that the base solved at least once in two tries, with {DECIDE}% intervals (two looks):", "",
            f"- accuracy {read['accuracy']}: {text(decide[0])} (safe = the lower end above -5; harmful = -5 or worse and the interval below 0)",
            f"- saving {read['saving']}: {text(decide[1], '%')} (enough = the lower end at least 10; too little = the upper end below 10)",
            f"- against the fixed caps {read['cap']}: " + ", ".join(f"{text(v) if v else 'spends less than STATE even uncut'} ({name})" for name, v in zip(CAPS, decide[2:]))
            + " (better = at least +2 with the lower end above 0, for both; no better = the upper end below +2 for one)", "",
            f"A method may be built on it: {'YES' if not lacks else 'NO, it lacks ' + '; '.join(lacks)}. (Registered apart from the verdict, which averages the domains.)"]
    if decide[0][2] < 0 and read["accuracy"] == "SAFE":
        head += ["", "The accuracy is LOWER than the base's: the interval lies below 0. \"Within 5 points\" is all that is claimed, not \"no loss\"."]
    empties = {name: v for kind in kinds for name, v in json.loads((c.ROOT / "lists" / f"{kind}.empty.json").read_text()).items()}
    if empties:
        head += ["", "Places of the registered list that stayed empty after every candidate was screened: " + ", ".join(f"{n} {h} of {w}" for n, (h, w) in empties.items())]
    if second:
        head += ["", "ConfSFT, the weaker stop weight, the brief prompt and the stop signal were measured at the first look only (first_look.md); the signal is repeated below unchanged."]
    if final == "UNDECIDED":
        head += ["", "No third look: this stays undecided." if second else "Next: 120 more long questions (stage \"more\"), then one last look. If screening finds fewer than "
                 f"{c.PLAN['min_second']}, there is none and UNDECIDED is final."]
    if public:
        head += ["", f"The lists were registered in the pushed commit {public['commit'][:12]}; the git server has it."]
    if absent:
        head += ["", f"The questions could NOT be checked against {', '.join(sorted(absent))}: these files were missing."]
    accepted = c.ROOT / "accepted.tsv"
    if accepted.exists():
        head += ["", "Results kept although the code or the settings changed after they were made:", *(f"- {line}" for line in accepted.read_text(encoding="utf-8").splitlines())]
    more, result["selection"] = missed(questions, arms, base, base_a, base_b, kinds)
    curves, result["curve"] = curve(questions, arms, base)
    lines = head + lines + curves + more + signal_lines(result)
    for name, file in CAPS.items():
        result.setdefault("budget", {})[name] = budgets = json.loads((c.ROOT / kinds[-1] / f"{file}.budget.json").read_text())
        lines += ["", f"Budgets, {name}: " + "; ".join(f"{b}: {v['budget']} tokens (mean {v['cap_tokens']:.0f}, STATE {v['state_tokens']:.0f})" for b, v in budgets.items())]
    name = "second_look" if second else "first_look"
    (c.ROOT / f"{name}.json").write_text(json.dumps(result, indent=1))
    (c.ROOT / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("gate", "labels", "ready", "registered", "verdict"))
    parser.add_argument("--second", action="store_true")
    parser.add_argument("--train", action="store_true", help="labels: the training chains only, before training")
    parser.add_argument("--gate-only", action="store_true", help="ready: before the lists exist")
    a = parser.parse_args()
    if a.what == "verdict":
        verdict(a.second)
    elif a.what == "ready":
        ready(a.gate_only)
    elif a.what == "registered":
        print(registered())
    elif a.what == "labels":
        labels(a.train)
    else:
        gate()


if __name__ == "__main__":
    main()
