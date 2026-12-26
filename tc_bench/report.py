"""The ThinkingCap tables for every model against the base model, from runs/<model>/<bench>/graded.jsonl.

    python tc_bench/report.py [--models base,ours,thinkingcap] [--json runs/report.json]

Definitions are BottleCap's (post of 2026-09-22):
  accuracy        mean over seeds of the per-seed accuracy, 95% t-interval across seeds; one-seed sets
                  (MMLU-Pro, MMMLU) a 95% Wilson interval over questions
  mean thinking   thinking tokens summed over the benchmark / number of responses
  delta mean      mean thinking of the model / mean thinking of the base - 1
  matched delta   exp(mean_i ln(c_i / b_i)) - 1 over questions, c_i and b_i the per-question mean thinking
                  (questions where either is 0 are left out)
  truncated %     thinking never closed (scores 0); looping %: compression-based loop detector (grade.py)
  Average row     macro mean over benchmarks of accuracy and of each delta column
Only (question, seed) pairs present for both models enter a comparison, so a partly finished run is compared
on what it has; the table says how many responses each row uses.
"""

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ORDER, RUNS  # noqa: E402

T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
       11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 20: 2.086, 24: 2.064, 31: 2.040}


def t95(df):
    return T95.get(df) or T95[min(T95, key=lambda k: abs(k - df))]


def load(model, bench):
    path = RUNS / model / bench / "graded.jsonl"
    if not path.exists():
        return None
    return {(g["id"], g["seed"]): g for g in map(json.loads, open(path, encoding="utf-8"))}


def accuracy(rows):
    seeds = sorted({s for _, s in rows})
    if len(seeds) == 1:
        n = len(rows)
        p = sum(g["correct"] for g in rows.values()) / n
        z = 1.96
        centre = (p + z * z / (2 * n)) / (1 + z * z / n)
        half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        return 100 * p, 100 * half, "wilson"
    per_seed = []
    for s in seeds:
        values = [g["correct"] for (q, seed), g in rows.items() if seed == s]
        per_seed.append(sum(values) / len(values))
    mean = statistics.mean(per_seed)
    half = t95(len(per_seed) - 1) * statistics.stdev(per_seed) / math.sqrt(len(per_seed))
    return 100 * mean, 100 * half, "t"


def per_question(rows, field):
    out = {}
    for (q, _), g in rows.items():
        out.setdefault(q, []).append(g[field])
    return {q: sum(v) / len(v) for q, v in out.items()}


def compare(base, other):
    keys = base.keys() & other.keys()
    b = {k: base[k] for k in keys}
    o = {k: other[k] for k in keys}
    acc_b, ci_b, kind = accuracy(b)
    acc_o, ci_o, _ = accuracy(o)
    tb = [g["thinking_tokens"] for g in b.values()]
    to = [g["thinking_tokens"] for g in o.values()]
    qb, qo = per_question(b, "thinking_tokens"), per_question(o, "thinking_tokens")
    logs = [math.log(qo[q] / qb[q]) for q in qb if qb[q] > 0 and qo[q] > 0]

    def mean(rows, field):
        return statistics.mean(g[field] for g in rows.values())

    def pct(rows, field):
        return 100 * sum(bool(g[field]) for g in rows.values()) / len(rows)

    return {
        "responses": len(keys), "interval": kind,
        "acc_base": acc_b, "ci_base": ci_b, "acc": acc_o, "ci": ci_o, "delta_acc": acc_o - acc_b,
        "think_base": statistics.mean(tb), "think": statistics.mean(to),
        "delta_think": 100 * (statistics.mean(to) / statistics.mean(tb) - 1) if statistics.mean(tb) else float("nan"),
        "matched": 100 * (math.exp(statistics.mean(logs)) - 1) if logs else float("nan"),
        "median_base": statistics.median(tb), "median": statistics.median(to),
        "answer_base": mean(b, "answer_tokens"), "answer": mean(o, "answer_tokens"),
        "total_base": mean(b, "total_tokens"), "total": mean(o, "total_tokens"),
        "trunc_base": pct(b, "truncated"), "trunc": pct(o, "truncated"),
        "loop_base": pct(b, "looping"), "loop": pct(o, "looping"),
    }


def table(model, rows):
    print(f"\n### {model} against base\n")
    print("| Benchmark | Responses | Acc. (base) | Acc. (" + model + ") | Δ acc. |")
    print("|---|---:|---:|---:|---:|")
    for bench, r in rows.items():
        ci = (lambda c: f" ±{c:.2f}" if r["interval"] == "t" else "")
        print(f"| {bench} | {r['responses']} | {r['acc_base']:.2f}%{ci(r['ci_base'])} | {r['acc']:.2f}%{ci(r['ci'])} "
              f"| {r['delta_acc']:+.2f}pp |")
    if rows:
        avg = {k: statistics.mean(r[k] for r in rows.values()) for k in ("acc_base", "acc", "delta_acc")}
        print(f"| **Average ({len(rows)})** | | **{avg['acc_base']:.2f}%** | **{avg['acc']:.2f}%** "
              f"| **{avg['delta_acc']:+.2f}pp** |")
    print("\n| Benchmark | Mean thinking | Δ mean | Matched Δ | Median thinking | Mean answer | Mean total "
          "| Trunc. % | Loop % |")
    print("|---|---|---:|---:|---|---|---|---|---|")
    for bench, r in rows.items():
        print(f"| {bench} | {r['think_base']:.0f} → {r['think']:.0f} | {r['delta_think']:+.1f}% | {r['matched']:+.1f}% "
              f"| {r['median_base']:.0f} → {r['median']:.0f} | {r['answer_base']:.0f} → {r['answer']:.0f} "
              f"| {r['total_base']:.0f} → {r['total']:.0f} | {r['trunc_base']:.1f} → {r['trunc']:.1f} "
              f"| {r['loop_base']:.1f} → {r['loop']:.1f} |")
    if rows:
        m = lambda k: statistics.mean(r[k] for r in rows.values())   # noqa: E731
        print(f"| **Average** | {m('think_base'):.0f} → {m('think'):.0f} | **{m('delta_think'):+.1f}%** "
              f"| {m('matched'):+.1f}% | {m('median_base'):.0f} → {m('median'):.0f} | {m('answer_base'):.0f} → "
              f"{m('answer'):.0f} | {m('total_base'):.0f} → {m('total'):.0f} | {m('trunc_base'):.1f} → {m('trunc'):.1f} "
              f"| {m('loop_base'):.1f} → {m('loop'):.1f} |")


# BottleCap's published xhigh numbers: accuracy (base, ThinkingCap) and mean thinking tokens (base, ThinkingCap).
REPORTED = {
    "aime26": (98.13, 94.27, 15663, 10934), "hmmt_feb26": (95.83, 94.70, 23211, 18099),
    "hmmt_nov25": (97.08, 96.04, 14443, 10037), "gpqa_diamond": (89.93, 88.04, 12772, 7267),
    "livecodebench": (91.14, 91.21, 28395, 22645), "mmlu_pro": (85.54, 84.67, 3725, 1591),
    "mmmlu": (85.38, 84.09, 1656, 571), "ifbench": (79.75, 79.71, 7961, 4266), "realworldqa": (83.25, 82.34, 992, 492),
    "aa_lcr": (81.75, 84.00, 2550, 1565), "tau2": (76.16, 75.15, 4584, 3168), "tbench2.1": (75.84, 75.28, 72871, 65092),
}


def harness_check(everything):
    """Our harness against BottleCap's on the two models both ran: if the base (and ThinkingCap) rows here are far
    from the published ones, the harness differs (prompt, grader, judge) and only within-harness deltas count."""
    print("\n### Harness check: this run against BottleCap's published numbers\n")
    print("| Benchmark | Base acc. here / BottleCap | ThinkingCap acc. here / BottleCap "
          "| Base thinking here / BottleCap | ThinkingCap thinking here / BottleCap |")
    print("|---|---|---|---|---|")
    for bench, (ab, at, tb, tt) in REPORTED.items():
        tc = everything.get("thinkingcap", {}).get(bench)
        any_row = tc or next((rows[bench] for rows in everything.values() if bench in rows), None)
        if not any_row:
            continue
        acc_tc = f"{tc['acc']:.2f} / {at:.2f}" if tc else f"- / {at:.2f}"
        think_tc = f"{tc['think']:.0f} / {tt}" if tc else f"- / {tt}"
        print(f"| {bench} | {any_row['acc_base']:.2f} / {ab:.2f} | {acc_tc} | {any_row['think_base']:.0f} / {tb} "
              f"| {think_tc} |")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="ours,thinkingcap", help="models compared with base")
    parser.add_argument("--json")
    arguments = parser.parse_args()
    everything = {}
    for model in [m for m in arguments.models.split(",") if m]:
        rows = {}
        for bench in ORDER:
            base, other = load("base", bench), load(model, bench)
            if base and other and base.keys() & other.keys():
                rows[bench] = compare(base, other)
        everything[model] = rows
        table(model, rows)
    harness_check(everything)
    if arguments.json:
        Path(arguments.json).write_text(json.dumps(everything, indent=1))


if __name__ == "__main__":
    main()
