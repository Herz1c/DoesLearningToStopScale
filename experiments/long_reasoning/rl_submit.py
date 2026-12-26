"""Submit once under the original Perun ledger lock, keeping pending jobs fully booked."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from experiments.long_reasoning import submit

R = Path("runs/stop_v3")
E = R/"e3"
X = Path("experiments/long_reasoning")
# name, previous stage, requested hours, program
PLAN = {"F6A": ("F1",1,"rl_smoke"), "F2": ("F6A",10,"rl_full"),
        "F6B": ("F2",1,"rl_smoke"), "F3": ("F6B",10,"rl_full"), "F4": ("F3",6,"rl_score")}
LIMIT = dict(F1=7,F2=10,F3=10,F4=6,F5=10,F6=7)


def book(jobs,stage):
    prev,hours,program=PLAN[stage]
    assert stage not in jobs and prev in jobs and jobs[prev]["id"].isdigit()
    dep=jobs[prev]
    assert dep["state"] in ("PENDING","RUNNING","COMPLETING","COMPLETED","CONFIGURING")
    totals=dict.fromkeys(LIMIT,0)
    for k,j in jobs.items():
        assert j["gpus"]==1
        totals[k[:2]]+=j.get("elapsed_seconds",j["reserved_hours"]*3600)/3600
    totals[stage[:2]]+=hours
    assert sum(totals.values())<=50 and all(v<=LIMIT[k] for k,v in totals.items())
    cmd=["sbatch","--parsable","--job-name=stopv3-"+stage,"--time="+str(hours*60)]
    if dep["state"]!="COMPLETED":
        cmd.extend(["--dependency=afterok:"+dep["id"],"--kill-on-invalid-dep=yes"])
    else:
        assert (R/"e1/dev.ok" if prev=="F1" else E/(prev+".ok")).is_file()
    cmd.extend([str(X/(program+".sh")),stage])
    return dict(state="SUBMITTING",reserved_hours=hours,gpus=1,previous=prev),cmd


def run(stages):
    os.umask(0o077)
    with (R/"ledger.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        jobs=submit.jobs=json.loads(submit.ledger.read_text())
        for name,j in jobs.items():
            if name in PLAN and j.get("id") and not submit.finished(j):
                submit.live_status(name,j)
        if stages==["account"]:
            submit.update()
            return
        for stage in stages:
            entry,cmd=book(jobs,stage)
            manifests=["smoke"] + ([] if stage=="F6A" else ["train"])
            if stage=="F4":
                manifests.append("score")
            for m in manifests:
                submit.command("sha256sum","--quiet","-c",str(E/(m+".sha256")))
            jobs[stage]=entry
            submit.save()
            jid=submit.command(*cmd).split(";")[0]
            assert jid.isdigit()
            jobs[stage].update(id=jid,state="PENDING")
            submit.save()
            print(stage,jid,flush=True)


if __name__=="__main__":
    if sys.argv[1:]==["watch"]:
        while True:
            run([])
            jobs=json.loads(submit.ledger.read_text())
            if "F4" in jobs and all(submit.finished(jobs[s]) for s in PLAN):
                run(["account"])
                break
            if any(jobs[s]["state"]!="COMPLETED" and submit.finished(jobs[s]) for s in PLAN if s in jobs):
                run(["account"])
                break
            time.sleep(45)
    else:
        run(sys.argv[1:])
