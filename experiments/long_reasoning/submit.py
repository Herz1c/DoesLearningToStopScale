"""One authoritative stop_v3 ledger on Perun. Re-running reconciles job IDs and never retries a failed job."""
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys

root = Path("runs/stop_v3")
ledger = root/"ledger.json"


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def save():
    temp = ledger.with_suffix(".tmp")
    temp.write_text(json.dumps(jobs, indent=2))
    temp.replace(ledger)


def finished(job):
    return "elapsed_seconds" in job or "verified_by" in job


def live_status(stage, job):
    """Keep the original reservation when the accounting service is offline."""
    jid = job["id"]
    try:
        info = command("scontrol", "show", "job", "-o", jid)
    except subprocess.CalledProcessError:
        # Aged-out jobs require an explicit independent review. An empty queue
        # alone never establishes that an allocation succeeded.
        return
    fields = dict(re.findall(r"(?:^|\s)(\w+)=(\S+)", info))
    if fields.get("JobId") != jid or fields.get("JobName") != "stopv3-"+stage:
        return
    state = fields["JobState"]
    job["state"] = state
    if state in ("COMPLETED","FAILED","TIMEOUT","CANCELLED","NODE_FAIL",
                 "OUT_OF_MEMORY","PREEMPTED","BOOT_FAIL","DEADLINE"):
        if state=="COMPLETED" and fields.get("ExitCode")!="0:0":
            return
        job.update(verified_by="scontrol", accounting_pending=True,
                   reported_runtime=fields.get("RunTime"), end_time=fields.get("EndTime"))
    save()


def update():
    for stage, job in jobs.items():
        if not job.get("id") or "elapsed_seconds" in job:
            continue
        try:
            data = command("sacct","-X","-n","-P","-j",job["id"],"--format=JobID,State,ElapsedRaw,AllocTRES%100")
        except subprocess.CalledProcessError:
            data = ""
        if not data and not finished(job):
            live_status(stage, job)
        for line in data.splitlines():
            jid, state, elapsed, tres = line.split("|")[:4]
            if jid != job["id"]:
                continue
            if finished(job) and state.split()[0].rstrip("+") in ("PENDING", "RUNNING", "COMPLETING"):
                continue
            job["state"] = state
            if state.split()[0].rstrip("+") in ("COMPLETED","FAILED","TIMEOUT","CANCELLED","NODE_FAIL",
                                                "OUT_OF_MEMORY","PREEMPTED","BOOT_FAIL","DEADLINE"):
                job.update(elapsed_seconds=int(elapsed), allocated=tres, accounting_pending=False)
            save()


def submit(stage, minutes):
    hours = minutes/60
    assert stage not in jobs and hours <= 7
    assert set(jobs) <= {"F1","F6"}
    booked = sum(j.get("elapsed_seconds", j["reserved_hours"]*3600)/3600 for j in jobs.values())
    assert booked+hours <= 50
    jobs[stage] = dict(state="SUBMITTING",reserved_hours=hours,gpus=1)
    save()  # Ambiguous submission needs reconciliation. Never submit twice on a lost connection.
    jid = command("sbatch","--parsable","--job-name=stopv3-"+stage,"--time="+str(minutes),
                  "experiments/long_reasoning/perun.sh",stage).split(";")[0]
    assert jid.isdigit()
    jobs[stage].update(id=jid,state="PENDING")
    save()


def main():
    update()
    if any(finished(j) and j["state"]!="COMPLETED" for j in jobs.values()):
        return "FAILED"
    if any("id" not in j for j in jobs.values()):
        return "CHECK_SUBMISSION"
    if "F1" in jobs and finished(jobs["F1"]):
        return "DONE" if (root/"e1/dev.ok").exists() else "FAILED"
    if "F6" not in jobs or (finished(jobs["F6"]) and "F1" not in jobs):
        for name in ("inputs","code","protocol","controller","handoff","dev/base/rollouts"):
            command("sha256sum","--quiet","-c",str(root/(name+".sha256")))
        reader = json.loads((root/"e0/reader.json").read_text())
        if reader["decision"]!="pass" or not reader["caps"]:
            return "HOLD"
        if "F6" not in jobs:
            submit("F6",30)
        elif (root/"e1/smoke.ok").exists():
            submit("F1",420)
        else:
            return "FAILED"
    return "WAIT"


if __name__=="__main__":
    os.umask(0o077)
    lock = (root/"ledger.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX)
    jobs = json.loads(ledger.read_text()) if ledger.exists() else {}
    print(main())
