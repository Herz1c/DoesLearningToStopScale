"""Do entropy features say when to stop, beyond where in the thinking we are?

    python entropy_viz/features.py                       # reads entropy_viz/viewer/data
    python entropy_viz/features.py --trace base --sets math500,gsm8k

Every readout boundary of a trace (its own scorer) becomes one example. All features are causal: known at
the boundary, before the next token is sampled.

    pos     log tokens so far, log paragraph index
    para    the paragraph just ended: mean entropy, surprisal, varentropy, share of digit tokens,
            entropy relative to the running mean of the thinking so far
    trans   this paragraph's entropy over the previous one's; the lower of the two over the running mean
    open    the next-token distribution at the boundary (what the model is about to open with):
            its entropy, P(</think>), P(doubt opener: Wait/But/Alternatively/Hmm/...),
            P(conclusion opener: So/Therefore/Thus/...). P from the stored top 5, so lower bounds.

Label: the boundary is at or after the settled point (forced answers right twice there and at every later
boundary). Models: logistic regression and a small MLP, 5-fold cross-validation grouped by question.

Besides AUC, a stop rule is simulated: stop at the first boundary whose predicted probability reaches a
threshold; the answer there counts as right with the share of forced answers that were right; no stop ->
the trace's own end and its own grade. The threshold is swept, and the table gives the thinking saved at the
largest threshold-free point whose accuracy loss stays within the budget.
"""

import argparse
import collections
import json
import math
from pathlib import Path

import numpy as np

THINK_CLOSE = 151668
DOUBT = {"Wait", "But", "Alternatively", "Hmm", "However", "Actually", "Hold", "Maybe", "Or", "Hmm,", "Wait,", "But,"}
CONCLUDE = {"So", "Therefore", "Thus", "Hence", "Final", "**", "So,", "Therefore,", "Thus,", "In"}
GROUPS = {"pos": ["logpos", "logk"],
          "para": ["H", "S", "V", "digits", "relH"],
          "trans": ["ratio_prev", "min2_rel"],
          "open": ["openH", "p_close", "p_doubt", "p_conclude"]}
SETS = {"pos": ["pos"], "pos+para": ["pos", "para"], "pos+para+trans": ["pos", "para", "trans"],
        "pos+open": ["pos", "open"], "all": ["pos", "para", "trans", "open"]}


def load(data_dir, traces):
    text = (data_dir / "index.js").read_text(encoding="utf-8")
    index = json.loads(text[text.index("{"):text.rindex("}") + 1])
    source = {q["qid"]: q["source"] for q in index["questions"]}
    rows = []
    for it in index["items"]:
        if it["trace"] not in traces or it["trace"] not in it["summary"]:
            continue
        summary = it["summary"][it["trace"]]
        if not summary["cuts"]:
            continue
        raw = (data_dir / "t" / f"{it['tid']}.js").read_text(encoding="utf-8")
        d = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
        sc = d["scorers"][it["trace"]]
        H, lp, V, ti, tp = sc["H"], sc["lp"], sc["V"], sc["ti"], sc["tp"]
        te, pieces, vocab = d["think_end"], d["pieces"], d["vocab"]
        spans = [s for s in d["spans"] if s[0] < te]
        end_of = {b: k for k, (a, b) in enumerate(spans)}
        prefix = np.concatenate([[0], np.cumsum(H[:te])]) if te else np.zeros(1)
        para_h = [float(np.mean(H[a:b])) for a, b in spans]
        settled = summary["settled"]
        for cut in d["forced"][it["trace"]]:
            b = cut["cut"]
            k = end_of.get(b)
            if k is None or b >= len(H):
                continue
            a = spans[k][0]
            running = prefix[b] / b
            top = [(vocab.get(str(i), ""), 2 ** p, i) for i, p in zip(ti[b], tp[b])]
            digits = sum(any(ch.isdigit() for ch in pieces[i]) for i in range(a, b)) / (b - a)
            prev = para_h[k - 1] if k else para_h[k]
            rows.append({
                "set": source[it["qid"]], "qid": it["qid"], "tid": it["tid"], "cut": b, "think": it["thinking_tokens"],
                "own_end": b == te, "knows": it["knows"],
                "right_share": sum(cut["right"]) / len(cut["right"]),
                "label": settled is not None and b >= settled,
                "logpos": math.log(b), "logk": math.log(k + 1),
                "H": para_h[k], "S": -float(np.mean(lp[a:b])), "V": float(np.mean(V[a:b])), "digits": digits,
                "relH": para_h[k] / max(running, 1e-3),
                "ratio_prev": para_h[k] / max(prev, 1e-3), "min2_rel": min(para_h[k], prev) / max(running, 1e-3),
                "openH": H[b],
                "p_close": sum(p for _, p, i in top if i == THINK_CLOSE),
                "p_doubt": sum(p for s, p, _ in top if s.strip() in DOUBT),
                "p_conclude": sum(p for s, p, _ in top if s.strip() in CONCLUDE)})
    return rows


def predictions(rows, columns, kind):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X = np.array([[r[c] for c in columns] for r in rows])
    y = np.array([r["label"] for r in rows])
    groups = np.array([r["qid"] for r in rows])
    p = np.zeros(len(rows))
    for train, test in GroupKFold(5).split(X, y, groups):
        model = (LogisticRegression(max_iter=3000) if kind == "logreg" else
                 MLPClassifier((32, 16), alpha=1e-2, max_iter=2000, early_stopping=True, random_state=0))
        model = make_pipeline(StandardScaler(), model).fit(X[train], y[train])
        p[test] = model.predict_proba(X[test])[:, 1]
    return p


def stop_outcomes(rows, p, saving):
    """Per trace (right, thinking used) of the rule 'stop at the first boundary with p >= t', t the largest
    threshold that saves at least `saving` of the thinking overall (None when no threshold does)."""
    traces = collections.defaultdict(list)
    for r, q in zip(rows, p):
        traces[r["tid"]].append((r, q))
    for v in traces.values():
        v.sort(key=lambda x: x[0]["cut"])
    total = sum(v[0][0]["think"] for v in traces.values())

    def run(threshold):
        out = {}
        for tid, v in traces.items():
            hit = next((r for r, q in v if q >= threshold and not r["own_end"]), None)
            out[tid] = (v[0][0]["knows"], v[0][0]["think"]) if hit is None else (hit["right_share"], hit["cut"])
        return out
    for threshold in sorted(set(np.round(p, 6)), reverse=True):
        out = run(threshold)
        if 1 - sum(u for _, u in out.values()) / total >= saving:
            return out
    return None


def bootstrap_gain(rows, mine, base, reps=2000, seed=0):
    """Accuracy difference (pp) of two outcome dicts, with a 95% bootstrap interval over questions."""
    qid = {r["tid"]: r["qid"] for r in rows}
    by_q = collections.defaultdict(list)
    for tid in mine:
        by_q[qid[tid]].append(mine[tid][0] - base[tid][0])
    keys = list(by_q)
    point = 100 * sum(sum(v) for v in by_q.values()) / len(mine)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(reps):
        pick = rng.choice(len(keys), len(keys))
        values = [x for k in pick for x in by_q[keys[k]]]
        draws.append(100 * np.mean(values))
    return point, np.percentile(draws, 2.5), np.percentile(draws, 97.5)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path(__file__).parent / "viewer" / "data")
    parser.add_argument("--trace", default="base", help="Comma-separated trace models (each with its own scorer)")
    parser.add_argument("--sets", default="gsm8k,math500,gpqa")
    parser.add_argument("--savings", default="25,50,75", help="Thinking saved (%%) at which accuracies are compared")
    arguments = parser.parse_args()
    from sklearn.metrics import roc_auc_score

    all_rows = load(arguments.data, set(arguments.trace.split(",")))
    savings = [float(x) / 100 for x in arguments.savings.split(",")]
    scopes = [(x,) for x in arguments.sets.split(",")] + [tuple(arguments.sets.split(","))]
    for scope in scopes:
        rows = [r for r in all_rows if r["set"] in scope]
        if len({r["label"] for r in rows}) < 2:
            continue
        tids = {r["tid"] for r in rows}
        own = np.mean([next(r["knows"] for r in rows if r["tid"] == t) for t in tids])
        print(f"\n=== {'+'.join(scope)} · traces of {arguments.trace} · {len(tids)} traces, {len(rows)} boundaries, "
              f"{100 * np.mean([r['label'] for r in rows]):.0f}% after settled · accuracy at own end {100 * own:.1f}%")
        print("accuracy of the stop rule at a given share of thinking saved; [gain over pos-only, same model, 95% CI]")
        print(f"{'features':16}{'model':8}{'AUC':>6}  " + "".join(f"{'saved ' + format(100 * x, '.0f') + '%':>30}" for x in savings))
        reference = {}
        for name, groups in SETS.items():
            columns = [c for g in groups for c in GROUPS[g]]
            for kind in ("logreg", "mlp"):
                p = predictions(rows, columns, kind)
                cells = []
                for x in savings:
                    out = stop_outcomes(rows, p, x)
                    if out is None:
                        cells.append(f"{'-':>30}")
                        continue
                    acc = 100 * np.mean([v[0] for v in out.values()])
                    if name == "pos":
                        reference[(kind, x)] = out
                        cells.append(f"{acc:12.1f}%{'':17}")
                    elif reference.get((kind, x)):
                        g, lo, hi = bootstrap_gain(rows, out, reference[(kind, x)])
                        cells.append(f"{acc:12.1f}% [{g:+5.1f} {lo:+5.1f},{hi:+5.1f}]")
                    else:
                        cells.append(f"{acc:12.1f}%{'':17}")
                print(f"{name:16}{kind:8}{roc_auc_score([r['label'] for r in rows], p):6.3f}  " + "".join(cells))

if __name__ == "__main__":
    main()
