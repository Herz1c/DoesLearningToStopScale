"""Explore 4B entropy diagnostics using stored outputs only."""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

out = Path(__file__).parent
repo = out.parents[1]
sys.path.insert(0, str(repo))
from stopping.answers import is_task_correct  # noqa: E402

s = (repo / "entropy_viz/viewer/data/index.js").read_text()
a = json.JSONDecoder().raw_decode(s[s.index("{") :])[0]
questions = {r["qid"]: r for r in a["questions"]}


def save(name, rows):
    df = pd.DataFrame(rows)
    print(df.round(4).to_string(index=False))
    df.to_csv(out / (name + ".csv"), index=False, float_format="%.6f")


rng = np.random.default_rng(42)


def ci(diff):
    return np.quantile(
        rng.choice(diff, (10000, len(diff))).mean(axis=1), [0.025, 0.975]
    )


forced = {}
for f in (repo / "runs/entropy_4b/forced").glob("*.jsonl"):
    forced[f.stem] = {
        (x["question_id"], x["sample"]): x["cuts"] for x in map(json.loads, f.open())
    }


def label(text):
    return next(
        (k for k in "ABCD" if is_task_correct("</think>" + text, k, "multiple_choice")),
        None,
    )


rows = []
boundaries = []
for r in a["items"]:
    q = r["qid"]
    s = r["sample"]
    m = r["trace"]
    src = questions[q]["source"]
    z = dict(
        q=q,
        s=s,
        model=m,
        src=src,
        acc=int(r["correct"] and r["finished"]),
        knows=int(r["knows"]),
        think=r["thinking_tokens"],
        total=r["tokens"],
        cap=int(not r["finished"]),
    )
    for k in r["summary"]:
        c = forced[m + "__" + k][q, s]
        if c and r["closed"]:
            z["end_" + k] = np.mean(c[-1]["right"])
    rows.append(z)
    if src != "gpqa" or m != "base":
        continue
    c = forced["base__base"][q, s]
    js = (repo / "entropy_viz/viewer/data/t" / (r["tid"] + ".js")).read_text()
    pieces = json.JSONDecoder().raw_decode(js[js.index("{") :])[0]["pieces"]
    paras = {p[1]: p for p in r["summary"]["base"]["paras"]}
    for x in c:
        t = x["cut"]
        if t >= r["think_end"]:
            continue
        p = paras[t]
        tail = "".join(pieces[max(0, t - 256) : t])
        opts = re.findall(r"\b[A-D]\b", tail)
        cue = bool(
            re.search(
                r"(?i)\b(?:answer is|correct (?:answer|option)|option [a-d] is correct|choose [a-d]|go with [a-d]|final answer|therefore|thus|conclusion)\b",
                tail,
            )
        )
        labels = list(map(label, x["answers"]))
        agree = bool(labels[0] and labels[0] == labels[1])
        boundaries.append(
            dict(
                q=q,
                s=s,
                t=t,
                plen=t - p[0],
                H=p[2],
                surp=p[3],
                var=p[4],
                both=int(all(x["right"])),
                cue=int(cue),
                options=len(opts),
                distinct=len(set(opts)),
                last=opts[-1] if opts else None,
                label=labels[0],
                agree=agree,
                hit=int(labels[0] == questions[q]["answer"]),
                value=np.mean(x["right"]),
            )
        )
df = pd.DataFrame(rows)
result = []
for src, g in df.groupby("src"):
    base = g[g.model == "base"].groupby("q").acc.mean()
    for m, h in g.groupby("model"):
        diff = h.groupby("q").acc.mean() - base
        lo, hi = ci(diff)
        result.append(
            dict(
                src=src,
                m=m,
                n=len(base),
                acc=h.acc.mean(),
                delta=diff.mean(),
                lo=lo,
                hi=hi,
                think=h.think.mean(),
                total=h.total.mean(),
                cap=h.cap.mean(),
                own_end=h["end_" + m].mean(),
                on_base_end=g[g.model == "base"]["end_" + m].mean(),
            )
        )
save("entropy", result)
b = pd.DataFrame(boundaries)
metrics = []
for cols in [
    ["t"],
    ["H"],
    ["t", "plen"],
    ["t", "plen", "H", "surp", "var"],
    ["t", "plen", "cue", "options", "distinct"],
]:
    pred = np.zeros(len(b))
    for tr, te in GroupKFold(5).split(b, groups=b.q):
        model = HistGradientBoostingClassifier(
            max_iter=50,
            max_leaf_nodes=7,
            min_samples_leaf=60,
            random_state=0,
            early_stopping=False,
        )
        model.fit(b.iloc[tr][cols], b.both.iloc[tr])
        pred[te] = model.predict_proba(b.iloc[te][cols])[:, 1]
    metrics.append(
        dict(
            features="+".join(cols),
            n=len(b),
            positive=b.both.mean(),
            auc=roc_auc_score(b.both, pred),
            brier=np.mean((b.both - pred) ** 2),
        )
    )
save("entropy_predict", metrics)
g = df[(df.src == "gpqa") & (df.model == "base")].set_index(["q", "s"])
results = []
for start in [512, 1024, 2048, 4096, 8192]:
    for mode in ["single", "agree", "repeat", "sparse", "lexical"]:
        valid = b[b.t >= start].copy()
        if mode == "lexical":
            valid = valid[(valid.cue == 1) & (valid.distinct == 1)].copy()
            valid["hit"] = [
                int(y == questions[q]["answer"]) for q, y in zip(valid.q, valid["last"])
            ]
        if mode == "sparse":
            valid = (
                valid[(valid.cue == 1) & (valid.distinct == 1)]
                .groupby(["q", "s"])
                .head(2)
            )
        valid["checks"] = valid.groupby(["q", "s"]).cumcount() + 1
        counts = valid.groupby(["q", "s"]).size()
        if mode not in ("single", "lexical"):
            if mode == "repeat":
                valid = valid[
                    valid.agree
                    & valid.groupby(["q", "s"]).agree.shift(1, fill_value=False)
                    & valid.label.eq(valid.groupby(["q", "s"]).label.shift(1))
                ]
            else:
                valid = valid[valid.agree]
        # At most the stored boundaries. Repeat requires same label across four answers.
        exits = valid.drop_duplicates(["q", "s"]).set_index(["q", "s"])
        joined = g.join(exits)
        change = joined.hit.fillna(joined.acc) - joined.acc
        lo, hi = ci(change.groupby(level=0).mean().values)
        calls = joined.checks.fillna(counts).fillna(0).sum() * (
            0 if mode == "lexical" else 1 if mode == "single" else 2
        )
        breakeven = (
            (joined.think - joined.t.fillna(joined.think)).sum() / calls
            if calls
            else None
        )
        results.append(
            dict(
                probes=calls / len(g),
                budget=breakeven,
                start=start,
                mode=mode,
                exits=len(exits),
                delta=change.mean(),
                lo=lo,
                hi=hi,
                lost=(change < 0).sum(),
                won=(change > 0).sum(),
                gross=1 - joined.t.fillna(joined.think).sum() / joined.think.sum(),
            )
        )
save("replay", results)

# Independent one-draw length assignment, other base draw for scoring.
# Pool both directions and resample whole questions, keeping repeated rows.
parts = []
gp = df[df.src == "gpqa"]
for sample in [0, 1]:
    base = gp[gp.model == "base"]
    selector = base[base.s == sample].set_index("q").think
    score = base[base.s != sample].set_index("q")
    for model in ["grpo", "pilot_trace"]:
        candidate = gp[gp.model == model].groupby("q")[["acc", "think"]].mean()
        parts.append(
            pd.DataFrame(
                dict(
                    model=model,
                    long=selector >= 8000,
                    base=score.acc,
                    acc=candidate.acc,
                    bt=score.think,
                    t=candidate.think,
                )
            )
        )
groups = pd.concat(parts)
summaries = []
for (model, long), group in groups.groupby(["model", "long"]):
    by_q = (group.acc - group.base).groupby(level=0).agg(["sum", "size"])
    ix = rng.integers(len(by_q), size=(10000, len(by_q)))
    estimates = by_q["sum"].values[ix].sum(axis=1) / by_q["size"].values[ix].sum(axis=1)
    lo, hi = np.quantile(estimates, [0.025, 0.975])
    summaries.append(
        dict(
            model=model,
            long=long,
            q=len(by_q),
            rows=len(group),
            base=group.base.mean(),
            acc=group.acc.mean(),
            delta=group.acc.mean() - group.base.mean(),
            lo=lo,
            hi=hi,
            bt=group.bt.mean(),
            t=group.t.mean(),
        )
    )
save("gpqa_length", summaries)
