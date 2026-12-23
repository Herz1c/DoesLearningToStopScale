"""Accuracy on held-out questions that every stored base draw solves (rounds made with prompt_screen.py prepare --guard).

    python analysis/generalization/guard.py --round r6
    python analysis/generalization/guard.py --round r7 --control-round r6

Every failure here is a loss, so a few hundred questions show a difference that 40 mixed ones cannot. The control is the
fresh `base` arm of the round, not the stored draws: those were used to pick the questions and are right by definition.
Tokens are compared with the stored draws 1-3, as in the report of prompt_screen.py. An arm's earlier replies to the same
questions are used too, so an arm may have more than one draw on a question.
"""

import argparse
import json

import numpy as np

import prompt_screen as p

DOMAINS = ("math", "code", "choice", "constraint", "tool")


def compare(draws, arm, control):
    """Points against the control, per task type and for all, and tokens saved against the stored draws."""
    qs = [q for q in sorted(control) if q in arm]
    domain = np.array([draws[q]["row"]["domain"] for q in qs])
    far = np.array([p.bucket_of(draws[q][0]["thinking_tokens"]) == ">=8k" for q in qs])
    right, base = (np.array([p.mean(side[q], "correct") for q in qs]) for side in (arm, control))
    mine = np.array([p.mean(arm[q], "tokens") for q in qs])
    stored = np.array([p.mean(p.reference_of(draws[q]), "tokens") for q in qs])
    index = np.random.default_rng(0).integers(0, len(qs), (10000, len(qs)))

    def part(mask):
        if not mask.any():
            return None
        points = 100 * (right - base)
        w = mask[index]
        n, total = np.maximum(w.sum(1), 1), (stored[index] * w).sum(1)
        return {"questions": int(mask.sum()), "right": float(100 * right[mask].mean()), "base": float(100 * base[mask].mean()),
                "points": float(points[mask].mean()), "points_ci": np.percentile((points[index] * w).sum(1) / n, [2.5, 97.5]).tolist(),
                "saved": float(100 * (1 - mine[mask].sum() / stored[mask].sum())),
                "saved_ci": np.percentile(100 * (1 - (mine[index] * w).sum(1) / np.maximum(total, 1)), [2.5, 97.5]).tolist()}

    everything = np.ones(len(qs), bool)
    return {"all": part(everything), **{d: part(domain == d) for d in DOMAINS}, ">=8k": part(far), "<8k": part(~far)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--round", required=True)
    parser.add_argument("--control", default="base")
    parser.add_argument("--control-round", help="the round that holds the fresh control (default: --round)")
    parser.add_argument("--against", default="v1_direct+soft2", help="tokens at >=8k are also compared with this arm")
    arguments = parser.parse_args()
    draws = p.base_draws()
    arms, judged = p.load(draws)
    new = {r["arm"] for r in p.read(p.OUT / arguments.round / "arms.jsonl")}
    control = p.load(draws, [arguments.control_round or arguments.round])[0][arguments.control]
    if not judged:
        print("Some programs are not judged yet: the code numbers are wrong.")
    out = {name: compare(draws, arms[name], control) for name in sorted(new)}
    print("| Arm | n | Right | Points against fresh base [95%] | " + " | ".join(DOMAINS) + " | >=8k: points; saved [95%] | Saved, all | Slope |")
    print("|---|---|---|---|" + "---|" * (len(DOMAINS) + 3))
    for name, r in out.items():
        a, long = r["all"], r[">=8k"]
        print(f"| {name} | {a['questions']} | {a['right']:.1f}% | {a['points']:+.1f} [{a['points_ci'][0]:+.1f}, {a['points_ci'][1]:+.1f}] | "
              + " | ".join(f"{r[d]['points']:+.1f}; {r[d]['saved']:.0f}%" for d in DOMAINS)
              + f" | {long['points']:+.1f}; {long['saved']:.0f}% [{long['saved_ci'][0]:.0f}, {long['saved_ci'][1]:.0f}] | {a['saved']:.0f}% | "
              f"{p.measure(draws, {q: arms[name][q] for q in control if q in arms[name]})['slope']:.2f} |")
    print(f"\nMore tokens saved at >=8k than {arguments.against}, in points of the base's tokens:")
    for name in out:
        if name != arguments.against and arguments.against in arms:
            sub = lambda arm: {q: arms[arm][q] for q in control if q in arms[arm]}  # noqa: E731
            r = p.paired(sub(name), sub(arguments.against), draws)
            print(f"  {name}: {r['more_saved']:+.1f} [{r['more_saved_ci'][0]:+.1f}, {r['more_saved_ci'][1]:+.1f}], "
                  f"accuracy {r['points']:+.1f} on {r['questions']} questions")
    (p.OUT / arguments.round / "guard.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
