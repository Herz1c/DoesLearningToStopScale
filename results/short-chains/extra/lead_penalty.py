# Our own extra look, not part of the rule: the replies with the presence penalty against the fixed limits of the first round, which cut replies WITHOUT the penalty (as in short_report.py: limit_at),
# also for long mathematics alone and with the answer format ignored. Reads only. Run from runs/short.
import json, collections, numpy as np
R = lambda f: [json.loads(l) for l in open(f)]
tags = json.load(open("dev.tags.json"))
def load(n, folder="first"):
    t = collections.defaultdict(list)
    for r in sorted(R(f"{folder}/{n}.grades.jsonl"), key=lambda r: (r["id"], r["sample"])): t[r["id"]].append(r)
    return t
base = load("base"); cuts = {(r["id"], r["sample"], r["cap"]): r for r in R("first/cap.jsonl")}
strict = lambda r: float(r["correct"])
free = lambda r: float(r["correct"] if "knows" not in r else r["knows"] and r["finished"])   # a cut reply has only "correct", which ignores format
long = [q for q in sorted(base) if tags[q]["band"] in ("8-32k", "32-100k")]
sets = {"long": long, "long math": [q for q in long if tags[q]["domain"] == "math"], "long choice": [q for q in long if tags[q]["domain"] == "choice"]}
arms = {"base+penalty": load("base", "penalty"), "B+penalty": load("B", "penalty"), "E+penalty": load("E", "penalty"), "B": load("B"), "E": load("E")}
rng = np.random.default_rng(0)
for g, ids in sets.items():
    pick = np.vstack([np.arange(len(ids)), rng.integers(0, len(ids), (2000, len(ids)))])
    for name, ok in (("correct", strict), ("knows and finished", free)):
        def arr(t): return np.array([[np.mean([r["tokens"] for r in t[q]]), np.mean([ok(r) for r in t[q]])] for q in ids])
        few = {q: base[q][:4] for q in ids}
        lim = [arr({q: [cuts.get((q, r["sample"], cap), r) for r in few[q]] for q in ids}) for cap in (2048, 4096, 8192, 16384, 32768)] + [arr(few)]
        P = np.array([l[pick].mean(1) for l in lim])      # limits x draws x 2
        out = []
        for a, t in arms.items():
            m = arr(t)[pick].mean(1)
            lead = []
            for d in range(len(pick)):
                o = np.argsort(P[:, d, 0]); lead.append(100 * (m[d, 1] - np.interp(m[d, 0], P[o, d, 0], P[o, d, 1])))
            out.append(f"{a} {lead[0]:+.1f} [{np.percentile(lead[1:], 2.5):+.1f};{np.percentile(lead[1:], 97.5):+.1f}]")
        print(f"{g} ({len(ids)}), {name}: " + ", ".join(out))
