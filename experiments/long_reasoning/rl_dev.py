"""Score dev only. Keep the paired step 50 comparison separate from deployment ranking."""
import csv
import json
from pathlib import Path
import sys
import time

from .results import ROOT, analyze, save

DEV=ROOT/"dev"
E=ROOT/"e3"
ARMS=[f"e3{method}_step{step}" for step in (50,20,30,40) for method in "ab"]


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def report(arm,device,started):
    assert arm in ARMS
    analyze([arm],DEV,arm)
    rows=read(DEV/(arm+".csv"))
    base,candidate=rows[:2]
    totals=dict(base=int(base["paid"]),candidate=int(candidate["paid"]))
    totals["saved"]=1-totals["candidate"]/totals["base"]
    assert abs(totals["saved"]*100-float(candidate["saved_pct"]))<1e-5
    (DEV/(arm+".cost.json")).write_text(json.dumps(totals,indent=2))
    (E/(arm+".device.json")).write_text(json.dumps(dict(device=device,wall_seconds=time.time()-started)))


def combine():
    rows=[]
    for arm in ARMS:
        info=json.loads((E/(arm+".device.json")).read_text())
        stats=[r for r in read(DEV/(arm+".csv")) if r["arm"]==arm]
        overall=stats[0]
        assert len(stats)==9 and int(overall["samples"])==800 and overall["group"]=="all"
        worst=min(float(r["delta_pp"]) for r in stats[1:])
        assert int(next(r["questions"] for r in stats if r["group"]=="8000-32000"))>=20
        passed=float(overall["delta_pp"])>=-1 and worst>=-3 and float(overall["saved_pct"])>=10
        rows.append(dict(**overall,**info,worst_pp=worst,passes=passed))
    save(E/"curve.csv",rows)
    analyze(ARMS[:2],E,"endpoint50")
    passed=sorted((r for r in rows if r["passes"]),key=lambda r:(int(r["paid"]),-r["worst_pp"],r["arm"]))
    candidate=passed[0]["arm"] if passed else None
    diff=read(E/"endpoint50-contrasts.csv")
    lines=["# RL development results", "",
           "The paired endpoint is B minus A at step 50. The table includes every planned checkpoint.", "",
           "| Arm | GPU | Correct / 800 | Change (pp) | Paid saved | Worst group (pp) | Pass |",
           "|---|---|---:|---:|---:|---:|---|"]
    for row in rows:
        lines.append(f'| {row["arm"]} | {row["device"]} | {row["correct"]} | {float(row["delta_pp"]):+.3f} | '
                     f'{float(row["saved_pct"]):.2f}% | {row["worst_pp"]:+.3f} | {row["passes"]} |')
    lines+=["","Paired step 50 changes with 95% intervals",""]
    for row in diff:
        if row["group"]=="all" and row["contrast"]=="second-first" and row["metric"] in ("accuracy_pct","saved_pct"):
            lines.append(f'- {row["metric"]} {row["estimate"]} pp [{row["ci_low"]}, {row["ci_high"]}]')
    lines+=["",f"Highest ranked qualifying RL checkpoint is {candidate}." if candidate else "No RL checkpoint qualified.",
            "Review grading, timing and any cross-device comparisons before locking a finalist. Confirmation remains sealed."]
    (E/"RESULTS.md").write_text("\n".join(lines)+"\n")
    (E/"review.json").write_text(json.dumps({"ranked":[r["arm"] for r in passed],"confirmation_open":False},indent=2))


if __name__=="__main__":
    if sys.argv[1:]==["combine"]:
        combine()
    else:
        report(sys.argv[1],sys.argv[2],int(sys.argv[3]))
