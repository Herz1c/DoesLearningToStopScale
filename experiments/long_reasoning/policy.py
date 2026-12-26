"""Fit question-weighted ridge models. Keep calibration decisions separate from the internal check."""
import collections
import itertools
import json
import math
import random

import numpy as np

from .controller import OUT, THRESHOLDS
from .reader import read

FAMILIES = ("time", "lexical", "entropy", "hidden")
RISKS = (.005, .01, .02, .05)


def vector(meta, state, family):
    elapsed = meta["elapsed_tokens"]
    x = [math.log2(elapsed), elapsed, *[int(meta["domain"] == d) for d in ("math", "code", "choice")]]
    if family == "lexical":
        x += meta["lexical"]
    if family == "entropy":
        x += meta["entropy"]
    if family == "hidden":
        return np.concatenate([x, state])
    return np.array(x, dtype=float)


def fit(x, y, ids):
    counts = collections.Counter(ids)
    w = np.array([1/counts[q] for q in ids])
    mu = np.average(x, axis=0, weights=w)
    sd = np.sqrt(np.average((x-mu)**2, axis=0, weights=w)).clip(min=1e-6)
    intercept = np.average(y, axis=0, weights=w)
    z = ((x-mu)/sd)*np.sqrt(w[:, None])
    # Dual ridge, scaling the penalty with input width to keep the state model regularized.
    dual = np.linalg.solve(z@z.T + x.shape[1]*np.eye(len(z)), (y-intercept)*np.sqrt(w[:, None]))
    return dict(mean=mu, scale=sd, coef=z.T@dual, intercept=intercept)


def predict(model, x):
    result = ((x-model["mean"])/model["scale"])@model["coef"]+model["intercept"]
    result[..., :2] = result[..., :2].clip(0, 1)
    return result


def decide(prediction, risk, streak, required):
    loss, _, saved = prediction
    streak = streak+1 if loss <= risk and saved > 0 else 0
    return streak, streak >= required


def compare(keys, predictions, truth, groups, risk, required, static=None):
    """Sparse cut diagnostics only. Include unreached paths with zero change and zero saving."""
    selected = {}
    streaks = collections.Counter()
    for i, (q, j, cut) in enumerate(keys):
        path = (q,j)
        if q not in groups or path in selected:
            continue
        if static is None:
            streaks[path], take = decide(predictions[i], risk, streaks[path], required)
        else:
            take = cut >= static[q]
        if take:
            selected[path] = truth[i]
    n = 2*len(groups)
    total = sum(selected.values(), start=np.zeros(3))
    return dict(exits=len(selected), loss=float(total[0]/n), change=float((total[1]-total[0])/n),
                saved=float(total[2]/n))


def diagnostics(meta, keys, truth, preds, groups):
    idx = [i for i, (q, _, _) in enumerate(keys) if q in groups]
    if not idx:
        return {"paths_with_cuts": 0}
    count = collections.Counter(keys[i][0] for i in idx)
    w = [1/count[keys[i][0]] for i in idx]
    return dict(questions=len(count), mse=np.average((truth[idx]-preds[idx])**2, axis=0, weights=w).tolist(),
                mean_prediction=np.average(preds[idx], axis=0, weights=w).tolist(),
                mean_observed=np.average(truth[idx], axis=0, weights=w).tolist(),
                loss_above_5pct=float(np.average(truth[idx,0]*(preds[idx,0]>.05), weights=w)))


def main():
    import torch
    split = json.loads((OUT/"split.json").read_text())
    meta, targets = read(OUT/"features.jsonl"), read(OUT/"targets.jsonl")
    states = torch.load(OUT/"states.pt", map_location="cpu", weights_only=True).numpy()
    assert len(meta) == len(targets) == len(states)
    keys = [t["key"] for t in targets]
    assert all(m["key"]==t["key"] and m["prefix_hash"]==t["prefix_hash"] for m,t in zip(meta,targets))
    y = np.array([[t["loss"],t["rescue"],t["saving"]] for t in targets])
    train = [i for i,(q,_,_) in enumerate(keys) if q in split["fit"]]
    cal = split["calibration"]
    options, scores, models, predictions = [], {}, {}, {}
    for family in FAMILIES:
        x = np.stack([vector(m, s, family) for m,s in zip(meta,states)])
        model = fit(x[train], y[train], [keys[i][0] for i in train])
        models[family] = model
        pred = predict(model, x)
        predictions[family] = pred
        scores[family] = diagnostics(meta, keys, y, pred, cal)
        shuffled = x.copy()
        bins = collections.defaultdict(list)
        for i,(q,_,cut) in enumerate(keys):
            if q in cal:
                bins[meta[i]["domain"], int(math.log2(cut))].append(i)
        rng = random.Random(31415)
        for indices in bins.values():
            shuffled[indices,5:] = x[rng.sample(indices,len(indices)),5:]
        scores[family]["shuffle"] = diagnostics(meta, keys, y, predict(model, shuffled), cal)
        for risk, required in itertools.product(RISKS, (1,2)):
            options.append(dict(family=family,risk=risk,required=required,
                                **compare(keys,pred,y,cal,risk,required)))
    # Require at least one observation for promotion. If none qualify retain a diagnostic, never-exit policy.
    passed = [o for o in options if o["exits"] and o["loss"]<=o["risk"] and o["change"]>=-.01 and o["saved"]>0]
    best = max(passed, key=lambda o:o["saved"]) if passed else dict(family="time",risk=-1,required=1)
    family = best["family"]
    domains = {q:m["domain"] for (q,_,_),m in zip(keys,meta)}
    static = {}
    for name in ("all", "math", "code", "choice"):
        group = [q for q in cal if name=="all" or domains.get(q)==name]
        if group:
            static[name] = [dict(budget=k,**compare(keys,None,y,group,None,None,{q:k for q in group}))
                            for k in THRESHOLDS]
    np.savez(OUT/"weights.npz", **models[family])
    policy = dict(selected=best, never_exit=not bool(passed), sparse_calibration=options, diagnostics=scores,
                  static_cut_diagnostics=static, mean_continuation_disagreement=float(np.mean(
                      [t["disagreement"] for t in targets if t["key"][0] in split["fit"]])))
    with (OUT/"policy.json").open("x") as f:
        json.dump(policy,f,indent=2)
    check = split["check"]
    report = compare(keys,predictions[family],y,check,best["risk"],best["required"])
    report["diagnostics"] = diagnostics(meta,keys,y,predictions[family],check)
    (OUT/"check.json").write_text(json.dumps(report,indent=2))
    print("locked policy",best,"check",report)


if __name__ == "__main__":
    main()
