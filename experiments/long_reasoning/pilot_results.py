"""Reproduce the E0 aggregate tables, including the natural fallbacks at early cuts."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
import numpy as np
from .results import ROOT, save


def main(out):
    folder=ROOT/"e0"
    with (folder/"base/rollouts.jsonl").open() as f:
        base={(r["question_id"],r["sample"]):r for r in map(json.loads,f)}
    assert len(base)==240 and all(r["closed"] for r in base.values())
    groups=defaultdict(list)
    waves={}
    seen=set()
    with (folder/"branches.jsonl").open() as f:
        for b in map(json.loads,f):
            k=tuple(b["key"])
            assert k not in seen
            seen.add(k)
            _,q,j,site,cut,variant,draw=k
            r=base[q,j]
            assert r["domain"]==b["domain"] and (site!="end" or b["identical"])
            waves[b["wave"]]=b["wave_seconds"]
            for size,n in [("short",1),("long",4)]:
                x=b[size]
                paid=cut+2+x["tokens"] if variant=="current" else None
                groups[(r["domain"],site,variant,b["cap"]*n)].append(
                    (q,j,draw,x["outcome"],x["tokens"],b["limit"]<n*b["cap"],paid,x["knows"],
                     151668 in b["ids"][:x["tokens"]]))
    assert len(seen)==3840
    print(len(waves),"waves, p50 p95",np.percentile(list(waves.values()),[50,95]))
    rows=[]
    rng=np.random.default_rng(42)
    for (domain,site,variant,cap),draws in sorted(groups.items()):
        natural={k:r for k,r in base.items() if r["domain"]==domain}
        right={k:int(r["correct"] and r["finished"]) for k,r in natural.items()}
        costs={k:r["tokens"] for k,r in natural.items()}
        path=defaultdict(list)
        counts=Counter()
        for q,j,d,outcome,t,clip,paid,loose,rep in sorted(draws):
            path[q,j].append(int(outcome=="correct"))
            counts[outcome]+=1
        assert all(len(v)==4 for v in path.values()) and len(natural)==80
        verdicts={k:np.mean(path[k]) if k in path else right[k] for k in right}
        deltas=defaultdict(list)
        for k,value in verdicts.items():
            deltas[k[0]].append(value-right[k])
        changes=np.array([np.mean(v)*100 for v in deltas.values()])
        lo,hi=np.percentile(rng.choice(changes,size=(10000,len(changes))).mean(1),[2.5,97.5])
        total=sum(costs.values())
        pooled=""
        if variant=="current":
            cost=sum(v for k,v in costs.items() if k not in path)+sum(x[6] for x in draws)/4
            pooled=100*(1-cost/total)
        rows.append(dict(domain=domain,site=site,variant=variant,cap=cap,paths=len(path),fallbacks=80-len(path),
                         draws=len(draws),correct=counts["correct"],unfinished=counts["unfinished"],
                         wrong=counts["wrong"],malformed=counts["malformed"],clipped=sum(x[5] for x in draws),
                         repeated=sum(x[8] for x in draws),loose=sum(x[7] for x in draws),
                         mean_answer=np.mean([x[4] for x in draws]),natural_correct=sum(right.values()),
                         natural_paid=total,natural_thinking=sum(r["thinking_tokens"] for r in natural.values()),
                         reached_natural_pct=100*np.mean([right[k] for k in path]),
                         reached_pct=100*counts["correct"]/len(draws),policy_pct=100*np.mean(list(verdicts.values())),
                         delta_pp=changes.mean(),low_pp=lo,high_pp=hi,paid_saved_pct=pooled,
                         disagreement_pct=100*np.mean([v[i]!=v[i+1] for v in path.values() for i in [0,2]])))
    save(out/"reader.csv",rows)


if __name__=="__main__":
    main(Path(sys.argv[1]))
