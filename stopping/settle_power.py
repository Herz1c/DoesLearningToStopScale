"""How often each accuracy reading of the study would come out if the truth were known: a simulation, no model output.

    python stopping/settle_power.py            # plain Python, half a minute

Assumed, not measured: on long questions the base's chance p of a right reply is uniform on 0-1; a question is kept when at
least one of two screening replies is right (the registered rule); the adapter's chance is p + change + a question's own
deviation (normal, sd 5 or 20 points; three seeds add 2 points each), cut to 0-1. The change is set so that its mean after the
cut is the stated one. 16 base replies and 3 x 8 of STATE per question. Interval: mean +- 2.178 standard errors, which is
the 97.06% interval of the registered verdict. The second look comes only after UNCLEAR and uses all 240 questions.
"""

import random
import statistics

Z, STUDIES, QUESTIONS = 2.178, 1000, 120


def question(rng, shift, spread):
    """(true change, measured change) of one kept question, in points."""
    while True:
        p = rng.random()
        if rng.random() < 1 - (1 - p) ** 2:
            break
    own, right, true = rng.gauss(0, spread), 0, 0.0
    for _ in range(3):
        q = min(1.0, max(0.0, p + (shift + own + rng.gauss(0, 2)) / 100))
        true += (q - p) / 3
        right += sum(rng.random() < q for _ in range(8))
    base = sum(rng.random() < p for _ in range(16))
    return 100 * true, 100 * (right / 24 - base / 16)


def reading(values):
    mean, error = statistics.fmean(values), statistics.stdev(values) / len(values) ** 0.5
    return "HARMFUL" if mean <= -5 and mean + Z * error < 0 else "SAFE" if mean - Z * error > -5 else "UNCLEAR"


def shift_for(change, spread):
    """The shift before the cut to 0-1 that gives the wanted mean change."""
    low, high = -60.0, 30.0
    for _ in range(12):
        middle = (low + high) / 2
        rng = random.Random(1)
        low, high = (low, middle) if statistics.fmean(question(rng, middle, spread)[0] for _ in range(4000)) > change else (middle, high)
    return (low + high) / 2


def main():
    print("| True change | Spread between questions | First look: safe | harmful | unclear | In the end: safe | harmful | unclear |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for change in (0, -1, -3, -5, -8):
        for spread in (5, 20):
            rng, shift = random.Random(f"{change}:{spread}"), shift_for(change, spread)
            first, last = [], []
            for _ in range(STUDIES):
                values = [question(rng, shift, spread)[1] for _ in range(QUESTIONS)]
                first.append(reading(values))
                last.append(first[-1] if first[-1] != "UNCLEAR" else reading(values + [question(rng, shift, spread)[1] for _ in range(QUESTIONS)]))
            share = lambda found, name: f"{100 * found.count(name) / STUDIES:.0f}%"  # noqa: E731
            print(f"| {change} | {spread} | " + " | ".join(share(found, name) for found in (first, last) for name in ("SAFE", "HARMFUL", "UNCLEAR")) + " |", flush=True)


if __name__ == "__main__":
    main()
