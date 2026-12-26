"""Verify complete training runs before releasing the next Slurm stage."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import random
import statistics
import sys

R=Path("runs/stop_v3")
C=Path("checkpoints/stop_v3")
E=R/"e3"


def read_run(arm):
    path=C/arm
    args=json.loads((path/"training_args.json").read_text())
    for k,v in dict(seed=0,steps=50,group=8,prompts=16,every=10,lr=1e-5,
                    max_tokens=32768,training_questions=802,
                    bonus=.0 if arm=="e3a" else .05).items():
        assert float(args[k])==v,(k,args[k])
    if arm=="e3a":
        assert int(args["max_seqs"])==256 and float(args["vllm_memory"])==.70
    else:
        assert int(args["completed"])==50 and int(args["resumed_after"])==18
    split=json.loads((R/"split/split.json").read_text())
    queue=list(split["training"])
    random.Random(0).shuffle(queue)
    assert len(set(queue))==802
    steps=list(map(json.loads,(path/"log.jsonl").read_text().splitlines()))
    assert len(steps)==50 and sum(t["active"] for t in steps)>0
    data=[]
    for step,t in enumerate(steps):
        if arm=="e3b" and step>=18:
            expected={"H200":(.70,256),"RTX":(.55,128)}[t["device"]]
            assert (t["engine_share"],t["max_seqs"])==expected
            if step>18 and steps[step-1]["device"]=="RTX":
                assert t["device"]=="RTX"
        rows=t["graded"]
        assert t["step"]==step+1 and len(rows)==128
        assert t["active"]==sum(abs(x["advantage"])>1e-6 for x in rows)
        if arm=="e3b":
            assert all("opens" in x and "leading_open" in x for x in rows)
            assert t["eligible_groups"]==t["bonus_groups"]
        for group in range(16):
            q=queue[16*step+group]
            base=split["base"][str(q)]
            batch=rows[8*group:8*group+8]
            assert [(r["question_id"],r["sample"]) for r in batch]==[(q,i) for i in range(8)]
            assert abs(sum(r["advantage"] for r in batch))<1e-9
            assert all(r["domain"]==base["domain"] and 0<r["tokens"]<=32768 for r in batch)
            assert all(r["bonus"]==float(args["bonus"])*(r["rank"] or 0.) for r in batch)
            if arm=="e3a":
                rewards=[1. if r["correct"] else (-1. if r["finished"] and not r["readable"] else -.5)
                         for r in batch]
                assert rewards==[r["reward"] for r in batch]
                assert [v-sum(rewards)/8 for v in rewards]==[r["advantage"] for r in batch]
            length=base["thinking"]
            bucket="below-2k" if length<2000 else "2k-8k" if length<8000 else "8k-32k" if length<32000 else "32k+"
            data.extend(dict(r,step=step+1,base_bucket=bucket) for r in batch)
    assert len(data)==6400
    return steps,data


def export(arm):
    steps,rows=read_run(arm)
    groups=defaultdict(list)
    for row in rows:
        for g in ["all",row["domain"],row["base_bucket"]]:
            groups[g].append(row)
    summary=[]
    for name,group in groups.items():
        byq=defaultdict(list)
        for r in group:
            byq[r["question_id"]].append(r)
        n=len(group)
        # Original control logs lack opening-tag counts. Its counterfactual eligibility is unknown.
        known=all("opens" in r for r in group)
        eligible=sum(any(r["rank"] is not None for r in g) for g in byq.values()) if known else None
        diff=sum(len({r["reward"] for r in g if r["correct"]})>1 for g in byq.values())
        entry=dict(arm=arm,group=name,questions=len(byq),answers=n,
                   correct_pct=100*sum(r["correct"] for r in group)/n,
                   paid=sum(r["tokens"] for r in group),
                   answer_mean=statistics.mean(r["tokens"]-r["thinking"] for r in group),
                   capped_pct=100*sum(not r["finished"] for r in group)/n,
                   unreadable_pct=100*sum(r["finished"] and not r["readable"] for r in group)/n,
                   active=sum(abs(r["advantage"])>1e-6 for r in group),
                   eligible_groups=eligible,eligible_fraction=eligible/len(byq) if known else None,
                   eligibility_observed=known,differentiated_groups=diff,
                   training_step_seconds=sum(t["step_seconds"] for t in steps) if name=="all" else "")
        for correct,label in [(True,"correct"),(False,"wrong")]:
            lengths=sorted(r["tokens"] for r in group if r["correct"]==correct)
            for p in (10,50,90,95):
                entry[f"{label}_p{p}"]=lengths[min(len(lengths)-1,len(lengths)*p//100)] if lengths else ""
        summary.append(entry)
    with (E/(arm+".training.csv")).open("w") as f:
        writer=csv.DictWriter(f,fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)
    print(summary[0])
    if arm=="e3b":
        _,a=read_run("e3a")
        assert [(r["question_id"],r["sample"]) for r in a]==[(r["question_id"],r["sample"]) for r in rows]
        with (R/"e3_comparison.csv").open("w") as f:
            for i,name in enumerate(["e3a","e3b"]):
                f.writelines((E/(name+".training.csv")).read_text().splitlines(True)[i:])


if __name__=="__main__":
    export(sys.argv[1])
