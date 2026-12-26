"""Measure suffix selection bias, validation format errors and reference length response."""

import json
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

out = Path(__file__).parent
root = Path(sys.argv[1])


def read(p, pat):
    for f in p.glob(pat):
        with f.open() as stream:
            yield from map(json.loads, stream)


def save(name, data):
    pd.DataFrame(data).to_csv(out / (name + ".csv"), index=False, float_format="%.6f")


data = []
for size in ["4b", "27b"]:
    folder = (root if size == "4b" else root / "code") / "runs" / (size + "_long_cal")
    for r in read(folder, "readouts*.jsonl"):
        c = r["cuts"]
        for j in [0, 1]:
            if not r["closed"] or not c or not c[-1]["right"][j]:
                continue
            i = len(c) - 1
            while i > 0 and c[i - 1]["right"][j]:
                i -= 1
            if i == len(c) - 1:
                continue
            x = c[i]
            data.append(
                dict(
                    size=size,
                    d=r["task"],
                    N=1,
                    selected=x["right"][1 - j],
                    end=c[-1]["right"][1 - j],
                    natural=r["knows"],
                    after=x["answer_tokens"][1 - j],
                    before=r["tokens"] - r["thinking_tokens"],
                    cut=x["cut"],
                    t=r["thinking_tokens"],
                    n=r["tokens"],
                )
            )
df = pd.DataFrame(data)
rows = []
for (size, d), g in df.groupby(["size", "d"]):
    rows.append(
        dict(
            size=size,
            d=d,
            n=len(g),
            second=g.selected.mean(),
            second_end=g.end.mean(),
            natural=g.natural.mean(),
            think_save=1 - g.cut.sum() / g.t.sum(),
            net_save=1 - (g.cut + g.after + 2).sum() / g.n.sum(),
            post=g.after.mean(),
            natural_post=g.before.mean(),
        )
    )
save("replication", rows)

rows = []
for size in ["4b", "27b"]:
    for model in ["base", "trace", "decision"]:
        xx = []
        for r in read(
            root / "runs" / (size + "_long") / "val" / model, "rollouts*.jsonl"
        ):
            xx.append(
                dict(
                    d=r["domain"],
                    multi=r["text"].count("</think>") > 1,
                    open=not r["closed"],
                    post=r["tokens"] - r["thinking_tokens"],
                    strict=r["correct"] and r["finished"],
                )
            )
        for d, g in pd.DataFrame(xx).groupby("d"):
            rows.append(
                dict(
                    size=size,
                    model=model,
                    d=d,
                    multi=g.multi.sum(),
                    open=g.open.sum(),
                    post_p50=g.post.median(),
                    post_p90=g.post.quantile(0.9),
                    post_max=g.post.max(),
                )
            )
save("format", rows)
frames = {}
for m in ["base", "grpo"]:
    frames[m] = pd.DataFrame(
        [
            dict(
                d=x["set"],
                q=x["id"],
                a=x["correct"],
                t=x["thinking_tokens"],
                n=x["tokens"],
            )
            for x in read(root / "runs/27b_reference" / m, "records.jsonl")
        ]
    )
rows = []
for d, g in frames["base"].groupby("d"):
    h = frames["grpo"][frames["grpo"].d == d]
    v = g.groupby("q").t.mean()
    u = h.groupby("q").t.mean()
    good = d != "livecodebench"
    rows.append(
        dict(
            d=d,
            n=len(v),
            base=g.a.mean() if good else None,
            adapter=h.a.mean() if good and len(h) else None,
            base_t=g.t.mean(),
            adapter_t=h.t.mean(),
            total_save=1 - h.n.mean() / g.n.mean(),
            rho=spearmanr(u, v).statistic if len(u) else None,
            p90_base=g.t.quantile(0.9),
            p90_adapter=h.t.quantile(0.9),
        )
    )
save("reference", rows)
