"""Re-grade the four additional draws at actual pilot cuts, math and choice only."""

import json
import sys
from pathlib import Path

import pandas as pd

out = Path(__file__).parent
sys.path.insert(0, str(out.parents[1]))
from evaluation.reference import grade_math  # noqa: E402
from stopping.answers import is_task_correct  # noqa: E402

root = Path(sys.argv[1]) / "runs"


def read(p, pat):
    for f in p.glob(pat):
        with f.open() as stream:
            yield from map(json.loads, stream)


rows = []
weights = []
for size in ["4b", "27b"]:
    cal = root / (size + "_long_cal")
    pilot = root / (size + "_long") / "pilot"
    gold = {
        f"0:{r['question_id']}:{r['sample']}": (
            r["task"],
            r["answer"],
            r["thinking_tokens"],
            r["tokens"],
            r["correct"] and r["finished"],
        )
        for r in read(cal, "rollouts*.jsonl")
        if r["task"] in ("multiple_choice", "math_boxed")
    }
    for r in read(pilot, "answers.jsonl"):
        if r["key"] not in gold:
            continue
        d, y, t, n, natural = gold[r["key"]]
        for a in r["answers"]:
            text = a["text"]
            ok = (
                (text.count("</think>") == 0 and grade_math(str(y), text)[0])
                if d == "math_boxed"
                else is_task_correct("</think>" + text, y, d)
            )
            rows.append(
                dict(
                    size=size,
                    d=d,
                    key=r["key"],
                    natural=natural,
                    strict=ok and a["finished"],
                    n=n,
                    total=r["cut"] + 2 + len(a["token_ids"]),
                    cut=r["cut"],
                    t=t,
                    finished=a["finished"],
                )
            )
    for r in read(pilot, "trace.jsonl"):
        n = len(r["completion_ids"])
        weights.append(
            dict(
                size=size,
                d=r["task"],
                short=r["cut"] < 2000,
                long=r["cut"] >= 8000,
                w=1 / n,
            )
        )
result = []
for (size, d), g in pd.DataFrame(rows).groupby(["size", "d"]):
    for name, h in [("all", g), ("long", g[g.t >= 8000])]:
        if not len(h):
            continue
        k = h.groupby("key").strict.sum()
        assert len(h) == 4 * len(k)
        result.append(
            dict(
                size=size,
                d=d,
                group=name,
                N=len(k),
                natural=h.natural.mean(),
                strict=h.strict.mean(),
                any_right=(k >= 1).mean(),
                all_right=(k == 4).mean(),
                finished=h.finished.mean(),
                saving=1 - h.total.sum() / h.n.sum(),
            )
        )
pd.DataFrame(result).to_csv(out / "fresh.csv", index=False, float_format="%.6f")
result = []
for (size, d), g in pd.DataFrame(weights).groupby(["size", "d"]):
    result.append(
        dict(
            size=size,
            d=d,
            n=len(g),
            short=g.short.mean(),
            long=g.long.mean(),
            short_weight=g.w[g.short].sum() / g.w.sum(),
            long_weight=g.w[g.long].sum() / g.w.sum(),
        )
    )
pd.DataFrame(result).to_csv(out / "weights.csv", index=False, float_format="%.6f")
