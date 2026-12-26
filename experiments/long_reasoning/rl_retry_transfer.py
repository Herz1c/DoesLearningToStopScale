"""Checked, encrypted Perun -> RTX handoff of the 08 recovery run."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

from . import relay, submit

R=Path("runs/stop_v3")
E=R/"e3"
W=E/"retry-transport"
C=Path("checkpoints/stop_v3")
WORK=C/"e3b_retry"
GROUP="stop_v3_rl_dec18"
STATE=["adapter_config.json","adapter_model.safetensors","optimizer.pt","rng.pt",
       "log.jsonl","training_args.json","state.sha256"]


def ready():
    with (R/"ledger.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        jobs=submit.jobs=json.loads(submit.ledger.read_text())
        job=jobs["F6C"]
        assert job["id"]=="212426"
        if not submit.finished(job):
            submit.live_status("F6C",job)
        if submit.finished(job) or (E/"retry-H200.ok").exists():
            (E/"retry-ledger.json").write_text(json.dumps(jobs,indent=2))
            return True
        return False


def mapping(n):
    assert 18<=n<=50
    files=[E/"retry-step",E/"retry-ledger.json"]
    files.extend(WORK/f"step{s}"/name for s in (20,30,40,50) if s<n for name in STATE[:2])
    if n>18:
        files.extend(WORK/f"step{n}"/name for name in STATE)
    dest={f:f for f in files}
    if n==18:
        for name in ["log.jsonl","optimizer.pt","latest/adapter_config.json","latest/adapter_model.safetensors"]:
            dest[WORK/"original"/name]=C/"e3b"/name
    return dest


def prepare():
    n=max([18]+[s for s in range(19,51) if (WORK/f"step{s}/state.sha256").is_file()])
    for s in sorted({20,30,40,50,n}):
        if 18<s<=n:
            subprocess.run(["sha256sum","--quiet","-c","state.sha256"],cwd=WORK/f"step{s}",check=True)
    (E/"retry-step").write_text(str(n)+"\n")
    files=mapping(n)
    manifest=E/"retry-bundle.sha256"
    manifest.write_text("".join(f"{relay.sha(f)}  {d}\n" for d,f in files.items()))
    with tarfile.open(W/"pack.tmp","w:gz",compresslevel=1) as archive:
        for d,f in [*files.items(),(manifest,manifest)]:
            assert f.is_file() and not f.is_symlink()
            archive.add(f,arcname=str(d),recursive=False)
    (W/"pack.tmp").replace(W/"pack")
    relay.log("Handoff checkpoint",n)


def install():
    manifest=E/"retry-bundle.sha256"
    with tempfile.TemporaryDirectory(dir=W) as tmp:
        folder=Path(tmp)
        allowed={manifest}|set().union(*(set(mapping(n)) for n in range(18,51)))
        seen=set()
        with tarfile.open(W/"received","r:gz") as archive:
            for item in archive:
                path=Path(item.name)
                assert path in allowed and path not in seen and item.isfile()
                seen.add(path)
                target=folder/path
                target.parent.mkdir(parents=True,exist_ok=True)
                with archive.extractfile(item) as src,target.open("xb") as dst:
                    shutil.copyfileobj(src,dst)
        files=mapping(int((folder/E/"retry-step").read_text()))
        assert seen==set(files)|{manifest}
        assert (folder/manifest).read_text()=="".join(f"{relay.sha(folder/d)}  {d}\n" for d in files)
        for dest in [*files,manifest]:
            dest.parent.mkdir(parents=True,exist_ok=True)
            if dest.exists():
                assert relay.sha(dest)==relay.sha(folder/dest)
            else:
                (folder/dest).replace(dest)
        relay.verify("e3/retry-bundle")


def main():
    role=sys.argv[1]
    assert role in ("perun","rtx")
    os.umask(0o077)
    W.mkdir(exist_ok=True,parents=True)
    lock=(W/"lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    relay.WORK=W
    relay.config=json.loads((R/"relay/access.json").read_text())
    relay.config["objects"][GROUP]=relay.config["objects"]["return"]
    relay.verify("e3/retry","e3/continuation")
    while time.time()<1797873840:
        try:
            if role=="perun":
                if not ready():
                    time.sleep(45)
                    continue
                if not (W/(GROUP+".sent")).exists():
                    if not (W/"pack").exists():
                        prepare()
                    relay.send(GROUP,W/"pack","DONE")
                    (W/"pack").unlink(missing_ok=True)
            else:
                if not (W/"receipt").exists():
                    receipt=relay.receive(GROUP,W/"received")
                    if receipt is None:
                        time.sleep(60)
                        continue
                    assert receipt["status"]=="DONE"
                    install()
                    relay.mark("receipt",json.dumps(receipt))
                    (W/"received").unlink(missing_ok=True)
                if not (W/(GROUP+".clean")).exists():
                    relay.cleanup(GROUP,json.loads((W/"receipt").read_text())["count"])
                if not (E/"all.ok").exists():
                    subprocess.run(["bash","experiments/long_reasoning/rl_finish.sh"],check=True)
            relay.log(role,"complete")
            return
        except relay.Retry as exc:
            relay.log(str(exc))
            time.sleep(90)
    raise RuntimeError("The signed transfer window ended")


if __name__=="__main__":
    main()
