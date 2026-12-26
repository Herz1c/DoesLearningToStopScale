"""Offline summaries. See REPORT.md for archive layout and limitations."""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

root = Path(sys.argv[1])
runs = root / "runs"
out = Path(__file__).parent
repo = out.parents[1]
sys.path.insert(0, str(repo))


def records(directory, pattern):
    for path in sorted(directory.glob(pattern)):
        with path.open() as f:
            yield from map(json.loads, f)


def save(name, rows):
    df = pd.DataFrame(rows)
    assert len(df)
    df.to_csv(out / (name + ".csv"), index=False, float_format="%.6f")
    print(name, df.round(3).to_string(index=False), flush=True)


def validation(path):
    data = pd.DataFrame(
        [
            dict(
                q=r["question_id"],
                d=r["domain"],
                s=r["sample"],
                a=int(r["correct"] and r["finished"]),
                t=r["thinking_tokens"],
                n=r["tokens"],
                k=int(r["knows"]),
                cap=int(not r["finished"]),
            )
            for r in records(path, "rollouts*.jsonl")
        ]
    )
    assert not data.duplicated(["q", "s"]).any()
    return data


cal, pilots, checks = [], [], []
for size in ("4b", "27b"):
    directory = runs / (size + "_long")
    inputs = directory.with_name(size + "_long_cal")
    if size == "27b":
        inputs = root / "code/runs/27b_long_cal"
    rows = []
    for r in records(inputs, "readouts*.jsonl"):
        t = r["thinking_tokens"]
        c = r["cuts"]
        yes = [all(x["right"]) for x in c]
        ok = bool(r["closed"] and c and yes[-1])
        first = next((i for i, x in enumerate(yes) if x), None)
        i = len(c)
        while i and yes[i - 1]:
            i -= 1
        rows.append(
            dict(
                d=r["task"],
                t=t,
                ok=ok,
                eligible=t * ok,
                tail=t - c[i]["cut"] if ok else 0,
                early=first is not None and first < len(c) - 1,
                reverse=first is not None and not all(yes[first:]),
                split=sum(sum(x["right"]) == 1 for x in c),
                cuts=len(c),
            )
        )
    df = pd.DataFrame(rows)
    assert len(df) == 1924
    trace = pd.DataFrame(
        [
            dict(
                d=x["task"],
                t=x["thinking_tokens"],
                cut=x["cut"],
                used=len(x["completion_ids"]) <= 40000,
            )
            for x in records(directory / "pilot", "trace.jsonl")
        ]
    )
    for d, g in [("all", df), *df.groupby("d")]:
        h = trace if d == "all" else trace[trace.d == d]
        cal.append(
            dict(
                size=size,
                d=d,
                N=len(g),
                usable=g.ok.sum(),
                share_tokens=g.eligible.sum() / g.t.sum(),
                conditional=g["tail"].sum() / g.eligible.sum(),
                all_tail=g["tail"].sum() / g.t.sum(),
                early=g.early.sum(),
                reversed=g.reverse.sum(),
                disagree=g.split.sum() / g.cuts.sum(),
                rows=len(h),
                kept=h.cut.sum() / h.t.sum(),
                median=h.cut.median(),
                p90=h.cut.quantile(0.9),
                over8k=(h[h.used].cut >= 8000).sum(),
            )
        )
    path = directory / "val"
    base = validation(path / "base")
    for model in ["base", "trace", "decision"]:
        x = validation(path / model)
        assert len(x) == 1200
        for d, g in [("all", x), *x.groupby("d")]:
            b = base if d == "all" else base[base.d == d]
            u = g.groupby("q").mean(numeric_only=True)
            v = b.groupby("q").mean(numeric_only=True)
            pilots.append(
                dict(
                    size=size,
                    model=model,
                    d=d,
                    acc=g.a.mean(),
                    knows=g.k.mean(),
                    think=g.t.mean(),
                    post=(g.n - g.t).mean(),
                    total=g.n.mean(),
                    total_saved=1 - g.n.mean() / b.n.mean(),
                    cap=g.cap.mean(),
                    rho=spearmanr(u.t, v.t).statistic,
                )
            )
        if model == "base":
            continue
        for low, high in [(0, 2000), (2000, 8000), (8000, 32000), (32000, np.inf)]:
            parts = []
            for a, b in itertools.combinations(sorted(base.s.unique()), 2):
                ix = base.s.isin([a, b])
                select = base[ix].groupby("q").t.mean()
                qs = select[(select >= low) & (select < high)].index
                if len(qs):
                    parts.append(
                        [
                            len(qs),
                            x[x.q.isin(qs)].a.mean()
                            - base[~ix & base.q.isin(qs)].a.mean(),
                        ]
                    )
            if parts:
                checks.append([size, model, low, *np.mean(parts, axis=0)])
save("calibration", cal)
save("validation", pilots)
save(
    "split_buckets",
    pd.DataFrame(checks, columns=["size", "model", "lower", "mean_n", "delta"]),
)
online = runs / "4b_online"
b = validation(online / "sel_base")
cps = root / "checkpoints/4b_online"
rng = np.random.default_rng(42)


def ci(arr):
    return np.quantile(
        rng.choice(arr, size=(10000, len(arr))).mean(axis=1), [0.025, 0.975]
    )


rows = []
for p in sorted((online / "sel").glob("*/*/rollouts.jsonl")):
    x = validation(p.parent)
    for lower in (0, 8000):
        v = b.groupby("q").mean(numeric_only=True)
        v = v[v.t >= lower]
        u = x.groupby("q").mean(numeric_only=True).loc[v.index]
        diff = u.a - v.a
        rows.append(
            [
                p.parent.name,
                lower,
                len(v),
                diff.mean(),
                *ci(diff.values),
                1 - u.t.mean() / v.t.mean(),
                1 - u.n.mean() / v.n.mean(),
                v.a.mean(),
                u.a.mean(),
            ]
        )
save(
    "online",
    pd.DataFrame(
        rows,
        columns="model lower n delta lo hi think_saved total_saved base acc".split(),
    ),
)
laser = []
for x in records(cps / "laser", "log.jsonl"):
    for i in range(0, len(x["answers"]), 8):
        group = x["answers"][i : i + 8]
        assert len(set(z[0] for z in group)) == 1
        kind = group[0][0]
        cross = (
            min(z[1] for z in group) <= x["targets"][kind] < max(z[1] for z in group)
        )
        laser.append(
            dict(
                block=(x["step"] - 1) // 10,
                kind=kind,
                target=x["targets"][kind],
                groups=1,
                cross=int(cross),
            )
        )
save(
    "laser",
    pd.DataFrame(laser).groupby(["block", "kind", "target"]).sum().reset_index(),
)
pairs = []
for p in sorted((cps / "dpo").glob("round*")):
    br = json.loads((p / "brake.json").read_text())
    answers = {r["question_id"]: r["domain"] for r in records(p, "answers.jsonl")}
    for d, stats in br["domains"].items():
        ps = [r for r in records(p, "pairs.jsonl") if answers[r["question_id"]] == d]
        pairs.append(
            dict(
                round=p.name,
                d=d,
                held=stats["held"],
                long_hold=br["long"]["held"],
                n=stats["questions"],
                shorten=sum(x["kind"] == "shorten" for x in ps),
                prefer_right=sum(x["kind"] == "right_over_wrong" for x in ps),
            )
        )
save("dpo", pairs)


# Compare short runs by independent half of the 8 base draws for bucket assignment.
def short(path):
    return pd.DataFrame(
        [
            dict(
                d=x["dataset"],
                q=x["id"],
                s=x["sample_index"],
                t=x["reasoning_tokens"],
                n=x["output_tokens"],
                a=int(x["correct"]),
                cap=int(x["truncated"]),
            )
            for x in records(path, "records.jsonl")
        ]
    )


base = short(root / "short/runs/27b/base")
rows = []
for label in ["mixG_full", "grpo_full1", "grpo_full2"]:
    cand = short(runs / "27b" / label)
    keys = ["d", "q"]
    u = cand.groupby(keys).mean(numeric_only=True)
    for parity in [0, 1]:
        ix = base.s % 2 == parity
        sel = base[ix].groupby(keys).t.median()
        v = base[~ix].groupby(keys).mean(numeric_only=True)
        assert v.index.equals(u.index)
        for low, high in [(0, 500), (500, 2000), (2000, np.inf)]:
            use = sel[(sel >= low) & (sel < high)].index
            g, h = v.loc[use], u.loc[use]
            rows.append(
                [
                    label,
                    parity,
                    low,
                    len(g),
                    g.a.mean(),
                    h.a.mean(),
                    (h.a - g.a).mean(),
                    g.cap.mean(),
                    1 - h.n.mean() / g.n.mean(),
                ]
            )
save(
    "short",
    pd.DataFrame(
        rows, columns="model parity lower n base acc delta cap total_saved".split()
    ),
)
