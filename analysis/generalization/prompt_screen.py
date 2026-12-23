"""Stage 0 of REPORT.md: how far does an instruction alone shorten Qwen3-4B's thinking, and at which lengths?

    python analysis/generalization/prompt_screen.py prepare --round r1                          # all six prompts
    bash analysis/generalization/prompt_screen.sh r1                                            # on the GPU box
    python analysis/generalization/prompt_screen.py report                                      # all rounds so far
    python analysis/generalization/prompt_screen.py prepare --round r2 --arms a,b --quota ...   # more for the best
    python analysis/generalization/prompt_screen.py prepare --round r4 --questions-of r1 --adapters half_a1/step50
                                            # trained by distill.py, no prompt; an arm "distilled half_a1/step50"

No training. The instruction is put before the question in the user message, as CRISP does for its teacher.
The questions are the 500 of the dev and old validation sets, which already have 4 stored base draws each, so no base
reply is generated again; the earlier trained models were run on the 200 dev questions and are put in the same table.
The sealed confirmation set is never read.

- Questions are sorted into length buckets by stored base draw 0 only. That draw is left out of the reference, because a
  question picked for one long draw is on average shorter the next time, which would look like a saving. The reference
  is draws 1-3.
- The slope is cov(arm, draw 0) / cov(reference, draw 0) in log tokens, so noise in single draws cancels.
  1 = every length shrinks by the same share; near 0 = the arm thinks for a fixed length whatever the question.
"""

import argparse
import collections
import json
import math
from pathlib import Path
import random

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/prompt_screen"
STOP = ROOT / "runs/stop_v3"
BASE = {"dev": STOP / "dev/base/rollouts.jsonl", "val": STOP / "archive/runs/4b_long/val/base/rollouts.jsonl",
        "sel": STOP / "archive/runs/4b_long_cal/rollouts.jsonl"}   # only the split's 160 selection questions: distill.py never trains on them
SPLIT = STOP / "split/split.json"
TRAINED = ("e1", "e2a", "e2b", "e2c", "e2d", "e3a_step50", "e3b_step50")     # stored dev replies of earlier models
BUCKETS = ((0, 500, "<500"), (500, 2000, "500-2k"), (2000, 8000, "2-8k"), (8000, 10 ** 9, ">=8k"))
# questions per bucket and domain in the first round; 40 of 66 are long, because that is where the trained models failed
QUOTA = {"<500": {"tool": 2, "choice": 2, "constraint": 2},
         "500-2k": {"choice": 5, "constraint": 3},
         "2-8k": {"math": 6, "code": 3, "choice": 3},
         ">=8k": {"math": 20, "code": 20}}
KEEP = ("thinking_tokens", "tokens", "correct", "knows", "finished")
# The same last line for every prompt: some of our tasks grade the form of the answer (tables, bare calls, one code block).
FORM = " This is about how you reason; give the final answer in exactly the form the task asks for."
PROMPTS = {
    # CRISP's two instructions, "math problem" changed to "task"
    "v1_direct": "Solve the following task concisely and correctly. Be direct: avoid unnecessary elaboration, redundant "
                 "steps, or restating the problem. Focus only on the key reasoning steps needed to reach the answer.",
    "v2_careful": "Solve the following task concisely and correctly. Prioritize a correct final answer above brevity. For "
                  "straightforward problems, be direct: avoid unnecessary elaboration, redundant steps, or restating the "
                  "problem. For difficult or multi-step problems, do NOT over-compress: keep every reasoning step needed "
                  "for correctness, including case analysis, edge cases, and a brief check of the final answer. Never omit "
                  "a step that the answer depends on.",
    # written from the abridged v3 and v4 in CRISP's Table 3; not their exact wording
    "v3_needed": "Solve the following task. Write only what is needed: omit restatements, narration, and obvious "
                 "arithmetic. Keep every logically necessary step, such as case splits, the key idea, and a one-line check.",
    "v4_expert": "Solve the following task, reasoning for an expert who wants only the essentials: state the key steps and "
                 "the decisive computation, and skip explanations of standard facts and narration. Include the case "
                 "analysis and checks that the answer requires.",
    # ours: aimed at repeated checking, and a request that is relative by construction
    "no_recheck": "Solve the following task. While reasoning, do not derive or check again anything you have already "
                  "established. If an approach is not working, switch to another one early. Check the final answer once, "
                  "then answer.",
    "half": "Solve the following task using about half as much reasoning as you normally would for a task of this "
            "difficulty. Harder tasks still deserve more reasoning than easier ones.",
}
# Words with which the model opens a paragraph that re-checks or starts over. In stored long replies these tokens (no
# leading space) stand almost only at the start of a paragraph, so a bias on them acts there and nowhere else. It works
# at each step, not on the total, so it cannot teach or impose a length. "ban" is NoWait (arXiv 2506.08343).
OPENERS = {"Wait": 14190, "But": 3983, "Alternatively": 92014, "Hmm": 80022, "However": 11209, "Maybe": 21390, "Another": 14037}
PENALTIES = {"soft1": 1.0, "soft2": 2.0, "ban": 100.0}      # subtracted from the logit of each of those words


def parts_of(arm):
    """An arm is a prompt, a penalty, or both joined by a plus sign: "half", "soft1", "half+soft1"."""
    prompt = next((p for p in arm.split("+") if p in PROMPTS), None)
    penalty = next((p for p in arm.split("+") if p in PENALTIES), None)
    if "+".join(p for p in (prompt, penalty) if p) != arm:
        raise SystemExit(f"unknown arm {arm}")
    return prompt, penalty


def read(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def bucket_of(tokens):
    return next(name for low, high, name in BUCKETS if low <= tokens < high)


def arm_fields(messages, arm):
    """What the generator gets for one arm: the prompt, and the bias if the arm has one."""
    prompt, penalty = parts_of(arm)
    return {"prompt": with_instruction(messages, prompt) if prompt else messages,
            **({"logit_bias": {str(t): -PENALTIES[penalty] for t in OPENERS.values()}} if penalty else {})}


def with_instruction(messages, arm):
    """The instruction goes before the last user message; a system message (tool tasks) stays as it is."""
    *before, last = messages
    assert last["role"] == "user"
    return [*before, {**last, "content": PROMPTS[arm] + FORM + "\n\n" + last["content"]}]


def base_draws(training=False):
    """{"dev:17": {"row": the question, 0..3: the stored draws}}; "sel" questions have draws 0 and 1 only, and so do the
    802 training questions, "trn", which are read only when asked for: they are never part of an evaluation"""
    out, split = collections.defaultdict(dict), json.loads(SPLIT.read_text())
    groups = {"sel": set(split["selection"]), "trn": set(split["training"])}
    for part, path in {**BASE, **({"trn": BASE["sel"]} if training else {})}.items():
        for line in path.open(encoding="utf-8"):
            r = json.loads(line)
            if part in groups and r["question_id"] not in groups[part]:
                continue
            q = out[f"{part}:{r['question_id']}"]
            q[r["sample"]] = {k: r[k] for k in KEEP}
            q["row"] = {k: v for k, v in r.items() if k not in
                        {*KEEP, "question_id", "sample", "closed", "text", "token_ids"}}
    assert all({0, 1} | (set() if name.startswith(("sel", "trn")) else {2, 3}) <= set(q) for name, q in out.items())
    return out


def reference_of(q, held=(1, 2, 3)):
    """The stored base draws a question is compared with; draw 0 only sorts it into a bucket."""
    return [q[k] for k in held if k in q]


def prepare(arguments):
    trained = [a for a in (arguments.adapters or "").split(",") if a]
    draws, arms = base_draws(arguments.training), arguments.arms.split(",") if arguments.arms else [] if trained else list(PROMPTS)
    quota = json.loads(arguments.quota) if arguments.quota else QUOTA
    used = {r["qid"] for path in OUT.glob("r*/arms.jsonl") if path.parent.name != arguments.round for r in read(path)}
    pool = collections.defaultdict(list)
    for q, d in draws.items():
        if q not in used and (arguments.with_selection or not q.startswith("sel:")):
            pool[bucket_of(d[0]["thinking_tokens"]), d["row"]["domain"]].append(q)
    rng = random.Random(arguments.seed)
    chosen = [q for name, domains in quota.items() for domain, n in domains.items()
              for q in rng.sample(sorted(pool[name, domain]), min(n, len(pool[name, domain])))]
    if arguments.questions_of:
        chosen = sorted({r["qid"] for name in arguments.questions_of.split(",") for r in read(OUT / name / "arms.jsonl")})
    if arguments.training:                      # student replies for distill.py --replies, and a sharp accuracy test
        chosen = sorted(q for q, d in draws.items() if q.startswith("trn:") and d[0]["correct"] and d[1]["correct"])
    if arguments.guard:                         # any failure here is a loss, so few questions show a small difference
        chosen = sorted({q for q, d in draws.items() if all(x["correct"] for x in reference_of(d, (0, 1, 2, 3)))}
                        | set(chosen if arguments.questions_of else ()))
    rng.shuffle(chosen)                         # every wave of the generator then holds a mix of lengths
    rows = [row for q in chosen for row in
            [{**draws[q]["row"], **arm_fields(draws[q]["row"]["prompt"], "" if arm == "base" else arm), "arm": arm, "qid": q} for arm in arms]
            + [{**draws[q]["row"], **arm_fields(draws[q]["row"]["prompt"], a.partition("+")[2]),
                "adapter": f"checkpoints/distill/{a.partition('+')[0]}", "arm": f"distilled {a}", "qid": q} for a in trained]]
    if arguments.skip_done:                     # load() puts the draws of all rounds together
        done = {(r["arm"], r["qid"]) for path in OUT.glob("r*/arms.jsonl") if path.parent.name != arguments.round
                for r in read(path)}
        rows = [r for r in rows if (r["arm"], r["qid"]) not in done]
    arms = arms + trained
    folder = OUT / arguments.round
    folder.mkdir(parents=True, exist_ok=True)
    path, text = folder / "arms.jsonl", "".join(json.dumps(r) + "\n" for r in rows)
    if (folder / "gen/rollouts.jsonl").exists() and path.read_text(encoding="utf-8") != text:
        raise SystemExit(f"{path} would change but rollouts for it exist; use another --round")
    path.write_text(text, encoding="utf-8")
    base = sum(np.mean([d["tokens"] for d in reference_of(draws[q])]) for q in chosen)
    print(f"{path}: {len(chosen)} questions x {len(arms)} arms = {len(rows)} rows, wave of {len(arms) * 33}")
    print(collections.Counter(bucket_of(draws[q][0]["thinking_tokens"]) for q in chosen))
    print(f"about {base * 0.85 * len(arms) / 1e6:.1f}M tokens for one draw each if every prompt saves 15%")


def looping(ids):
    """The last 40 tokens occur at least five times in the last 4000."""
    tail, window = ids[-40:], ids[-4000:]
    return len(tail) == 40 and sum(window[i:i + 40] == tail for i in range(len(window) - 39)) >= 5


def load(draws, rounds=None):
    """{arm: {qid: [draws]}} from every round or the named ones, and whether all programs are judged."""
    found, judged = collections.defaultdict(lambda: collections.defaultdict(list)), True
    for path in sorted(OUT.glob("r*/gen*/rollouts.jsonl")):
        if rounds and path.parent.parent.name not in rounds:
            continue
        rows = read(path.parent.parent / "arms.jsonl")
        judged &= (path.parent / ".judged").exists()
        for line in path.open(encoding="utf-8"):
            if not line.strip().endswith("}"):
                continue                        # the generator is still writing this line
            r = json.loads(line)
            row = rows[r["question_id"]]
            if row["qid"].startswith("trn:") and not rounds:
                continue                        # training questions never enter an evaluation
            assert r["prompt"] == row["prompt"]
            found[row["arm"]][row["qid"]].append(
                {**{k: r[k] for k in KEEP}, "loop": not r["finished"] and looping(r["token_ids"]),
                 # an answer given inside the thinking never reaches the reader; the grader accepts it, this does not
                 "correct": bool(r["correct"] and r["closed"]), "open": not r["closed"]})
    return found, judged


def load_trained(draws):
    found = {}
    for name in TRAINED:
        path = STOP / f"dev/{name}/rollouts.jsonl"
        if path.exists():
            arm = found[f"trained {name}"] = collections.defaultdict(list)
            for line in path.open(encoding="utf-8"):
                r = json.loads(line)
                q = f"dev:{r['question_id']}"
                assert r["prompt"] == draws[q]["row"]["prompt"]
                arm[q].append({**{k: r[k] for k in KEEP}, "loop": not r["finished"] and looping(r["token_ids"])})
    return found


def log_mean(side):
    return np.mean([math.log(max(1, d["thinking_tokens"])) for d in side])


def mean(side, key):
    return np.mean([d[key] for d in side])


def measure(draws, arm, held=(1, 2, 3)):
    """The numbers of one arm on its own questions; `held` are the stored base draws it is compared with."""
    qs = sorted(arm)
    first = np.array([math.log(max(1, draws[q][0]["thinking_tokens"])) for q in qs])
    bucket = np.array([bucket_of(draws[q][0]["thinking_tokens"]) for q in qs])
    domain = np.array([draws[q]["row"]["domain"] for q in qs])
    mine, reference = [arm[q] for q in qs], [reference_of(draws[q], held) for q in qs]
    y, x = np.array([log_mean(d) for d in mine]), np.array([log_mean(d) for d in reference])
    total, total_ref = (np.array([mean(d, "tokens") for d in side]) for side in (mine, reference))
    gain = 100 * np.array([mean(a, "correct") - mean(b, "correct") for a, b in zip(mine, reference)])
    knows = 100 * np.array([mean(a, "knows") - mean(b, "knows") for a, b in zip(mine, reference)])
    rng = np.random.default_rng(0)
    resamples = rng.integers(0, len(qs), (4000, len(qs)))

    def slope(i):
        centred = first[i] - first[i].mean()
        return float(centred @ y[i] / (centred @ x[i]))

    def ratio(i):
        return float(np.exp((y[i] - x[i]).mean())) if len(i) else None

    def points(i):
        return float(gain[i].mean()) if len(i) else None

    def interval(statistic, mask):
        values = [statistic(i[mask[i]]) for i in resamples if mask[i].sum() > 1]
        return np.percentile(values, [2.5, 97.5]).tolist() if values else [math.nan] * 2

    far, index = bucket == ">=8k", np.arange(len(qs))
    where = {name: np.flatnonzero(bucket == name) for *_, name in BUCKETS}
    r = {"questions": len(qs), "long": int(far.sum()), "draws": sum(map(len, mine)),
         "slope": slope(index), "slope_ci": interval(slope, np.ones(len(qs), bool)),
         "ratio": {name: ratio(i) for name, i in where.items()}, "ratio_long_ci": interval(ratio, far),
         "long_tokens_saved": float(1 - total[far].sum() / total_ref[far].sum()),
         "tokens_saved": float(1 - total.sum() / total_ref.sum()),
         "accuracy_long": points(where[">=8k"]), "accuracy_long_ci": interval(points, far),
         "accuracy_short": points(np.flatnonzero(~far)), "accuracy_any_format": float(knows.mean()),
         "unfinished": sum(not d["finished"] for side in mine for d in side),
         "loops": sum(d.get("loop", False) for side in mine for d in side),
         "answer_tokens": float(np.mean([mean(d, "tokens") - mean(d, "thinking_tokens") for d in mine])),
         "answer_tokens_reference": float(np.mean([mean(d, "tokens") - mean(d, "thinking_tokens") for d in reference])),
         "long_by_domain": {name: [ratio(np.flatnonzero(far & (domain == name))), points(np.flatnonzero(far & (domain == name)))]
                            for name in ("math", "code")}}
    r["passes_0a"] = bool(r["ratio"][">=8k"] and r["ratio"][">=8k"] <= 0.85 and 0.9 <= r["slope"] <= 1.1)
    return r


def paired(arm, other, draws):
    """An arm against another arm (the best prompt) on the questions both have, base-long ones only."""
    qs = [q for q in sorted(set(arm) & set(other)) if bucket_of(draws[q][0]["thinking_tokens"]) == ">=8k"]
    if len(qs) < 5:
        return None
    a, b, base = (np.array([mean(side[q], "tokens") for q in qs]) for side in
                  (arm, other, {q: reference_of(draws[q]) for q in qs}))
    logs = np.array([log_mean(arm[q]) - log_mean(other[q]) for q in qs])
    points = 100 * np.array([mean(arm[q], "correct") - mean(other[q], "correct") for q in qs])
    i = np.random.default_rng(0).integers(0, len(qs), (4000, len(qs)))
    saved = 100 * ((b - a)[i].sum(1) / base[i].sum(1))
    ci = lambda v: np.percentile(v, [2.5, 97.5]).tolist()  # noqa: E731
    return {"questions": len(qs), "more_saved": float(100 * (b - a).sum() / base.sum()), "more_saved_ci": ci(saved),
            "ratio": float(np.exp(logs.mean())), "ratio_ci": np.exp(ci(logs[i].mean(1))).tolist(),
            "points": float(points.mean()), "points_ci": ci(points[i].mean(1))}


def report(arguments):
    draws = base_draws()
    prompts, judged = load(draws, arguments.rounds and arguments.rounds.split(","))
    arms = {"base, stored draw 1": measure(draws, {q: [d[1]] for q, d in draws.items() if 3 in d}, held=(2, 3)),
            **{name: measure(draws, arm) for name, arm in load_trained(draws).items()},
            **{name: measure(draws, prompts[name]) for name in sorted(prompts, key=lambda a: (a.count("+"), "soft" in a or a == "ban", a))}}
    cell = lambda v, form=".2f": "-" if v is None else format(v, form)
    lines = ["Reference: stored base draws 1-3 of the same questions. Ratio = geometric mean of thinking tokens against it "
             "(1 = no change). Buckets by stored base draw 0. Accuracy = change in points, strict grading."]
    if not judged:
        lines.append("**Some programs are not judged yet: the accuracy of the prompts is wrong for code.**")
    lines += ["", "| Arm | Questions (long) | Slope [95%] | Thinking ratio ≥8k [95%] | 2-8k | 500-2k | <500 | Tokens saved ≥8k | "
              "Accuracy ≥8k [95%] | Accuracy <8k | ≥8k math ratio, points | ≥8k code ratio, points | Unfinished | Loops | Answer tokens |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in arms.items():
        lines.append(f"| {name} | {r['questions']} ({r['long']}) | {r['slope']:.2f} [{r['slope_ci'][0]:.2f}, {r['slope_ci'][1]:.2f}] | "
                     f"{cell(r['ratio']['>=8k'])} [{r['ratio_long_ci'][0]:.2f}, {r['ratio_long_ci'][1]:.2f}] | "
                     + " | ".join(cell(r["ratio"][b]) for b in ("2-8k", "500-2k", "<500"))
                     + f" | {100 * r['long_tokens_saved']:.0f}% | {cell(r['accuracy_long'], '+.1f')} "
                     f"[{r['accuracy_long_ci'][0]:+.1f}, {r['accuracy_long_ci'][1]:+.1f}] | {cell(r['accuracy_short'], '+.1f')} | "
                     + " | ".join(", ".join((cell(a), cell(b, "+.1f"))) for a, b in r["long_by_domain"].values())
                     + f" | {r['unfinished']}/{r['draws']} | {r['loops']} | {r['answer_tokens']:.0f} ({r['answer_tokens_reference']:.0f}) |")
    against = {name: r for name in prompts if name != arguments.against and arguments.against in prompts
               and (r := paired(prompts[name], prompts[arguments.against], draws))}
    if against:
        lines += ["", f"Against `{arguments.against}` on the same questions with ≥8k base thinking. More saved = tokens saved beyond "
                  "it, in points of the base's tokens.", "", "| Arm | Questions | More saved [95%] | Thinking ratio [95%] | "
                  "Accuracy, points [95%] |", "|---|---|---|---|---|"]
        lines += [f"| {name} | {r['questions']} | {r['more_saved']:+.1f} [{r['more_saved_ci'][0]:+.1f}, {r['more_saved_ci'][1]:+.1f}] | "
                  f"{r['ratio']:.2f} [{r['ratio_ci'][0]:.2f}, {r['ratio_ci'][1]:.2f}] | "
                  f"{r['points']:+.1f} [{r['points_ci'][0]:+.1f}, {r['points_ci'][1]:+.1f}] |" for name, r in sorted(against.items())]
    text = "\n".join(lines) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    name = "_".join(["report", *arguments.rounds.split(",")] if arguments.rounds else ["report"])
    (OUT / f"{name}.json").write_text(json.dumps({"programs_judged": judged, "arms": arms, "against": against}, indent=2), encoding="utf-8")
    (OUT / f"{name.replace('report', 'REPORT')}.md").write_text("# Prompt-only screen, Qwen3-4B\n\n" + text, encoding="utf-8")
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("prepare", "report"))
    parser.add_argument("--round", default="r1")
    parser.add_argument("--arms", help="prepare: comma-separated prompts (default: all six)")
    parser.add_argument("--quota", help="prepare: JSON like QUOTA; questions of earlier rounds are not used again")
    parser.add_argument("--questions-of", help="prepare: the same questions as these rounds (new arms, paired comparison)")
    parser.add_argument("--adapters", help="prepare: folders under checkpoints/distill, run without a prompt; x/step50+soft2 adds the penalty")
    parser.add_argument("--with-selection", action="store_true", help="prepare: also draw from the 160 selection questions")
    parser.add_argument("--training", action="store_true", help="prepare: the training questions that both stored base draws solve")
    parser.add_argument("--guard", action="store_true", help="prepare: the held-out questions that every stored "
                        "base draw solves; add the arm \"base\" as control")
    parser.add_argument("--skip-done", action="store_true", help="prepare: leave out what an earlier round has drawn")
    parser.add_argument("--rounds", help="report: only these rounds, e.g. r4 for questions that had no part in any choice")
    parser.add_argument("--against", default="v1_direct", help="report: the arm every other one is also compared with")
    parser.add_argument("--seed", type=int, default=20261222)
    arguments = parser.parse_args()
    {"prepare": prepare, "report": report}[arguments.step](arguments)


if __name__ == "__main__":
    main()
