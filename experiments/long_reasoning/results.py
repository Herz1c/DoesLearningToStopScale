"""Aggregate stop_v3 dev runs. Resample whole questions, matching samples and arms."""
import csv
import json
import os
import random
from pathlib import Path
import sys
import numpy as np

ROOT = Path(os.environ.get("R", "runs/stop_v3"))
COLUMNS = ["accuracy_pct","paid_mean","thinking_mean","post_close_mean","extras_mean",
           "cap_pct","duplicate_pct","unclosed_pct","saved_pct"]
BOUNDS = [(0,2000),(2000,8000),(8000,32000),(32000,40000)]


def save(path, records):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as stream:
        writer=csv.DictWriter(stream, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        for row in records:
            writer.writerow({k:round(float(v),6) if isinstance(v,float) else v for k,v in row.items()})
    tmp.replace(path)


def load(arm, questions):
    table={}
    with (ROOT/"dev"/arm/"rollouts.jsonl").open() as stream:
        for r in map(json.loads,stream):
            q,j = r["question_id"],r["sample"]
            assert (q,j) not in table and 0<=q<200 and j in range(4)
            assert all(questions[q][s]==r[s] for s in ("prompt","domain"))
            t,h = r["tokens"],r["thinking_tokens"]
            ids=r["token_ids"]
            assert t==len(ids) and h==(ids.index(151668)+1 if 151668 in ids else t)
            assert r["closed"]==(151668 in ids)
            x=r.get("extra_tokens",0)
            assert x>=0 and (arm!="e1" or "extra_tokens" in r)
            table[q,j]=[100*int(r["correct"] and r["finished"]), t+x, h, t-h, x,
                        100*int(not r["finished"]),100*int(ids.count(151668)>1),100*int(not r["closed"])]
    assert len(table)==800
    return np.array([table[key] for key in sorted(table)]).reshape(200,4,-1)


def weights(domains, rng):
    n=len(domains)
    w=np.zeros((10001,n))
    strata=[np.flatnonzero(domains==name).tolist() for name in dict.fromkeys(domains)]
    for row in w[1:]:
        draw=[q for ids in strata for q in rng.choices(ids,k=len(ids))]
        row[:]=np.bincount(draw,minlength=n)
    w[0]=1
    return w/n


def analyze(arms,out,stem):
    out.mkdir(exist_ok=True,parents=True)
    with (ROOT/"inputs/dev.jsonl").open() as f:
        questions=list(map(json.loads,f))
    assert len(questions)==200
    domains=np.array([q["domain"] for q in questions])
    assert len(set(domains))==5 and all(sum(domains==d)==40 for d in set(domains))
    data={a:load(a,questions) for a in ["base",*arms]}
    avg=data["base"][:,:,2].mean(1)
    groups={"all":np.ones(200,dtype=bool)}
    groups.update({str(d):domains==d for d in sorted(set(domains))})
    # Fixed stop_v3 base has three eligible bins, with no questions at >=32k.
    assert max(avg)<32000
    for lo,hi in BOUNDS[:3]:
        mask=(avg>=lo)&(avg<hi)
        assert mask.sum()>=20
        groups[f"{lo}-{hi}"]=mask
    contrasts={a+"-base":{a:1,"base":-1} for a in arms}
    if len(arms)==4:
        a,b,c,d=arms
        contrasts={"B-A":{b:1,a:-1},"D-C":{d:1,c:-1},"C-A":{c:1,a:-1},
                   "D-B":{d:1,b:-1},"D-C-B+A":{d:1,c:-1,b:-1,a:1}}
    elif len(arms)==2:
        contrasts["second-first"]={arms[1]:1,arms[0]:-1}
    rows, comparisons, hazards=[],[],[]
    rng=random.Random(0)
    for group,mask in groups.items():
        w=weights(domains[mask],rng)
        summary={}
        base=data["base"][mask]
        for arm,values in data.items():
            v=values[mask]
            m=w @ v.mean(1)
            saved=np.zeros(len(m)) if arm=="base" else 100*(1-m[:,1]/summary["base"][:,1])
            summary[arm]=np.column_stack([m,saved])
            if len(arms)==4 and arm=="base":
                continue
            right=v[:,:,0]>0
            before=base[:,:,0]>0
            row=dict(group=group,arm=arm,questions=len(v),samples=right.size,correct=right.sum(),
                     losses=(before&~right).sum(),rescues=(~before&right).sum(),
                     paid=v[:,:,1].sum(),thinking=v[:,:,2].sum(),post_close=v[:,:,3].sum(),
                     extras=v[:,:,4].sum(),caps=v[:,:,5].sum()//100,duplicates=v[:,:,6].sum()//100,
                     paid_p50=np.median(v[:,:,1]),paid_p95=np.percentile(v[:,:,1],95),
                     delta_pp=m[0,0]-summary["base"][0,0])
            row.update(zip(COLUMNS,summary[arm][0]))
            rows.append(row)
        for label,signs in contrasts.items():
            diff=sum(summary[name]*sign for name,sign in signs.items())
            low,high=np.sort(diff[1:],axis=0)[[250,9749]]
            for i,metric in enumerate(COLUMNS):
                comparisons.append(dict(group=group,contrast=label,metric=metric,estimate=diff[0,i],
                                        ci_low=low[i],ci_high=high[i]))
    for arm,v in data.items():
        closed=v[:,:,7]==0
        pos=v[:,:,2]-closed.astype(int)
        for lo,hi in BOUNDS:
            risk=int((pos>=lo).sum())
            events=int(((pos>=lo)&(pos<hi)&closed).sum())
            hazards.append(dict(arm=arm,lower=lo,upper=hi,at_risk=risk,first_closes=events,
                                hazard=events/risk if risk else ""))
    save(out/(stem+".csv"),rows)
    save(out/(stem+"-contrasts.csv"),comparisons)
    save(out/(stem+"-hazards.csv"),hazards)
    if len(arms)==1:
        arm=arms[0]
        overall=rows[1]
        sub=[r for r in rows if r["arm"]==arm and r["group"]!="all"]
        passed=overall["delta_pp"]>=-1-1e-10 and overall["saved_pct"]>=10-1e-10 and min(r["delta_pp"] for r in sub)>=-3-1e-10
        lines=[f"# {arm} · development", "", "Point screen " + ("passed" if passed else "missed"),"",
               "| Group | Questions | Strict correct | Change (pp) | Paid saved | Losses | Rescues |",
               "|---|---:|---:|---:|---:|---:|---:|"]
        for r in [overall,*sub]:
            lines.append(f'| {r["group"]} | {r["questions"]} | {r["correct"]}/{r["samples"]} | '
                         f'{r["delta_pp"]:+.3f} | {r["saved_pct"]:.2f}% | {r["losses"]} | {r["rescues"]} |')
        lines.extend(["","95% paired intervals from 10,000 question resamples within domain",""])
        for r in comparisons:
            if r["group"]=="all" and r["metric"] in ("accuracy_pct","saved_pct"):
                lines.append(f'- {r["metric"]} change from {r["ci_low"]:+.3f} to {r["ci_high"]:+.3f} pp')
        lines.extend(["",f"[Token counts and error rates]({stem}.csv) · [Intervals]({stem}-contrasts.csv) · "
                      f"[First closes]({stem}-hazards.csv)",""])
        (out/(stem+".md")).write_text("\n".join(lines))


if __name__=="__main__":
    analyze(sys.argv[3:],Path(sys.argv[1]),sys.argv[2])
