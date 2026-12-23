"""The final comparison on all 660 held-out questions: rounds r12 and r13, rules in runs/prompt_screen/r12/PLAN.md.

    python analysis/generalization/verdict.py --rounds r12            # stop, or make a second draw?
    python analysis/generalization/verdict.py --rounds r12,r13        # the claim

Only fresh draws of the named rounds count for the arms. The base value of a question is the mean of its stored draws.
In the two length groups draw 0 is left out of that mean, because it decides which group a question is in.
Intervals: bootstrap over questions.
"""

import argparse

import numpy as np

import prompt_screen as p

MODEL = "distilled gate2_close/step50"
PROMPTS = ("v1_direct", "v1_direct+soft2")
DOMAINS = ("math", "code", "choice", "constraint", "tool")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rounds", required=True)
    rounds = parser.parse_args().rounds.split(",")
    draws = p.base_draws()
    arms, judged = p.load(draws, rounds)
    if not judged:
        raise SystemExit("some programs are not judged yet")
    questions = sorted(draws)
    base = {q: p.reference_of(draws[q], (0, 1, 2, 3)) for q in questions}
    held = {q: p.reference_of(draws[q]) for q in questions}
    domain = np.array([draws[q]["row"]["domain"] for q in questions])
    far = np.array([p.bucket_of(draws[q][0]["thinking_tokens"]) == ">=8k" for q in questions])
    near = ~far
    earlier = {r["qid"] for path in p.OUT.glob("r*/arms.jsonl") if path.parent.name not in ("r12", "r13") for r in p.read(path)}
    fresh = np.array([q not in earlier for q in questions])
    everything = np.ones(len(questions), bool)
    parts = {"all": everything, ">=8k": far, "<8k": near, "not used before": fresh, **{d: domain == d for d in DOMAINS}}
    index = np.random.default_rng(0).integers(0, len(questions), (10000, len(questions)))

    def values(side, key):
        return np.array([p.mean(side[q], key) for q in questions])

    right_all = {"base": values(base, "correct"), **{a: values(d, "correct") for a, d in arms.items() if len(d) == len(questions)}}
    tokens_all = {a: values(base if a == "base" else arms[a], "tokens") for a in right_all}
    right_held, tokens_held = ({**side, "base": values(held, key)} for side, key in ((right_all, "correct"), (tokens_all, "tokens")))

    def compare(a, b, mask):
        """Points and extra tokens saved (in points of the base's tokens) of a against b, with 95% intervals."""
        by_length = mask is far or mask is near
        right, tokens = (right_held, tokens_held) if by_length else (right_all, tokens_all)
        w = mask[index]
        points, more = 100 * (right[a] - right[b]), 100 * (tokens[b] - tokens[a])
        n, total = w.sum(1), (tokens["base"][index] * w).sum(1)
        return {"points": points[mask].mean(), "points_ci": np.percentile((points[index] * w).sum(1) / n, [2.5, 97.5]),
                "more": more[mask].sum() / tokens["base"][mask].sum(),
                "more_ci": np.percentile((more[index] * w).sum(1) / total, [2.5, 97.5])}

    def show(r):
        return (f"{r['points']:+5.1f} [{r['points_ci'][0]:+5.1f}, {r['points_ci'][1]:+5.1f}] points, "
                f"{r['more']:+5.1f} [{r['more_ci'][0]:+5.1f}, {r['more_ci'][1]:+5.1f}] tokens saved")

    print("rounds", rounds, {a: sum(map(len, arms[a].values())) for a in arms}, "open replies",
          {a: sum(x["open"] for d in arms[a].values() for x in d) for a in arms})
    for a in right_all:
        if a == "base":
            continue
        slope = p.measure(draws, arms[a])["slope"]
        print(f"\n{a} against the base, slope {slope:.2f}")
        for name, mask in parts.items():
            print(f"  {name:16s} n={mask.sum():3d} right {100 * right_all[a][mask].mean():5.1f} | {show(compare(a, 'base', mask))}")
    for b in PROMPTS:
        if b in right_all:
            print(f"\n{MODEL} against {b}")
            for name, mask in parts.items():
                print(f"  {name:16s} n={mask.sum():3d} | {show(compare(MODEL, b, mask))}")

    first, _ = p.load(draws, ["r12"])            # the stronger prompt is chosen on r12 alone
    stronger = max(PROMPTS, key=lambda b: values(first[b], "correct").mean())
    whole, long = compare(MODEL, stronger, everything), compare(MODEL, stronger, far)
    print(f"\nstronger prompt in r12: {stronger}")
    if rounds == ["r12"]:
        stop = (whole["points"] < 0 and whole["more"] < 5) or long["points"] < -5
        print("RULE:", "stop, no r13" if stop else "second draw (r13)")
        return
    b_all, b_long = compare(MODEL, "base", everything), compare(MODEL, "base", far)
    a = b_all["points"] >= -2 and b_all["more"] >= 20
    b = b_long["points"] >= -2
    c = (whole["points_ci"][0] > 0 and whole["more"] >= -3) or (long["more"] >= 5 and long["more_ci"][0] > 0 and long["points"] >= -2)
    print("RULES: (a) against the base, all:", a, "| (b) against the base, long:", b, "| (c) against the stronger prompt:", c)


if __name__ == "__main__":
    main()
