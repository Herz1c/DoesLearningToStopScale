"""How often each verdict of the study would come out if the truth were known: a simulation, no model output.

    python stopping/settle_power.py            # well under a minute

The verdict is the study's own (settle_report.verdict_of) with both looks: whatever is UNDECIDED at 120 long questions is judged
again at 240. Assumed, not measured:

- the base's chance p of a right reply is uniform on 0-1; a question is kept when at least one of two screening replies is right;
- STATE's chance is p + change + a question's own deviation (normal, sd 5 or 20 points) + a deviation of each of the three seeds
  that is the same on every question (sd 2 points), cut to 0-1. The change is set so that its mean after the cut is the stated one;
- the caps' chance is STATE's minus the stated gap, with a deviation of 15 points per question;
- the base's tokens are log-normal (mean 14,000, sd 0.35 in the logarithm); STATE saves the stated share, sd 15 points per question;
- 16 replies per question of the base and of each cap, 3 x 8 of STATE.

Intervals are mean +- 2.178 standard errors (the ratio's by linearisation). The study takes percentiles of a bootstrap over the
same questions, which for means of 120 or more values is nearly the same. As in the study, they do not hold the seeds' deviation:
the table shows what that costs. A second look with only 100-119 new questions is a little weaker than here.
"""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stopping.settle_report import readings, verdict_of  # noqa: E402

Z, STUDIES, QUESTIONS, SEED_SD = 2.178, 2000, 120, 2.0
NAMES = ("HOLDS WITHIN 5 POINTS", "SAFE, NO GAIN", "COLLAPSES", "UNDECIDED")


def kept(rng, count):
    """Chances of `count` questions that the screening keeps."""
    p = rng.random(4 * count + 50)
    return p[rng.random(len(p)) < 1 - (1 - p) ** 2][:count]


def shift_for(change, spread):
    """The shift before the cut to 0-1 that gives the wanted mean change."""
    rng = np.random.default_rng(1)
    p = kept(rng, 40000)
    noise = rng.normal(0, np.hypot(spread, SEED_SD), len(p))
    low, high = -60.0, 30.0
    for _ in range(30):
        middle = (low + high) / 2
        mean = 100 * np.mean(np.clip(p + (middle + noise) / 100, 0, 1) - p)
        low, high = (low, middle) if mean > change else (middle, high)
    return (low + high) / 2


def ask(rng, shift, spread, seeds, saving, gap):
    """Per question: STATE right, base right, STATE tokens, base tokens, cap 1 right, cap 2 right."""
    p, own = kept(rng, QUESTIONS), rng.normal(0, spread, QUESTIONS)
    each = np.clip(p + (shift + own + seeds[:, None]) / 100, 0, 1)
    state, tokens = rng.binomial(8, each).sum(0) / 24, rng.lognormal(np.log(14000) - 0.35 ** 2 / 2, 0.35, QUESTIONS)
    caps = [rng.binomial(16, np.clip(each.mean(0) + (rng.normal(0, 15, QUESTIONS) - gap) / 100, 0, 1)) / 16 for _ in range(2)]
    return np.array([state, rng.binomial(16, p) / 16, tokens * (1 - rng.normal(saving, 15, QUESTIONS) / 100), tokens, *caps])


def judged(rows):
    def mean(d, scale=100.0):
        value, error = scale * d.mean(), scale * d.std(ddof=1) / len(d) ** 0.5
        return value, value - Z * error, value + Z * error
    state, base, spent, before, *caps = rows
    ratio = spent.mean() / before.mean()
    _, low, high = mean(ratio * before - spent, 100 / before.mean())
    return mean(state - base), (100 * (1 - ratio), 100 * (1 - ratio) + low, 100 * (1 - ratio) + high), *(mean(state - cap) for cap in caps)


def main():
    print("| True change | Spread | Saving | Gap to the caps | First look: accuracy safe / harmful | In the end: " + " | ".join(NAMES) + " |")
    print("| ---: | ---: | ---: | ---: | ---: |" + " ---: |" * len(NAMES))
    cases = [(change, spread, 22, 12) for change in (0, -1, -3, -5, -8) for spread in (5, 20)]
    for change, spread, saving, gap in cases + [(-1, 5, 14, 12), (-1, 5, 6, 12), (-1, 5, 22, 4), (-1, 5, 22, 0)]:
        rng, shift, first, last = np.random.default_rng(abs(hash((change, spread, saving, gap)))), shift_for(change, spread), [], []
        for _ in range(STUDIES):
            seeds = rng.normal(0, SEED_SD, 3)
            rows = ask(rng, shift, spread, seeds, saving, gap)
            look = judged(rows)
            first.append(readings(*look)["accuracy"])
            final = verdict_of(*look)
            last.append(final if final != "UNDECIDED" else verdict_of(*judged(np.hstack([rows, ask(rng, shift, spread, seeds, saving, gap)]))))
        share = lambda found, name: f"{100 * found.count(name) / STUDIES:.0f}%"  # noqa: E731
        print(f"| {change} | {spread} | {saving}% | {gap} | {share(first, 'SAFE')} / {share(first, 'HARMFUL')} | " + " | ".join(share(last, n) for n in NAMES) + " |", flush=True)


if __name__ == "__main__":
    main()
