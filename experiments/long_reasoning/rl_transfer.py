"""Send verified adapters, training logs and completed dev evaluations to RTX via the existing encrypted relay."""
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

from . import relay
from .rl_dev import ARMS

R=Path("runs/stop_v3")
C=Path("checkpoints/stop_v3")
E=R/"e3"
W=E/"transport"
GROUP="stop_v3_rl_dec17"


def entries(n):
    assert n in (2,4,6,8)
    files=[R/"e3_comparison.csv",E/"perun-count",E/"F4.ok",E/"ledger-snapshot.json"]
    for stage,arm in [("F2","e3a"),("F3","e3b")]:
        files.extend([E/(stage+".sha256"), E/(stage+".ok"), E/(arm+".training.csv"),
                      C/arm/"training_args.json", C/arm/"log.jsonl",R/"logs"/(arm+".log")])
        files.extend(C/arm/f"step{step}"/name for step in (20,30,40,50)
                     for name in ("adapter_config.json","adapter_model.safetensors"))
    for arm in ARMS[:n]:
        files.extend(E/(arm+suffix) for suffix in [".ok",".device.json",".sha256"])
        files.extend(R/"dev"/(arm+suffix) for suffix in ["/rollouts.jsonl",".json",".cost.json",".md",
                                                         ".csv","-contrasts.csv","-hazards.csv"])
        files.append(R/"logs"/(arm+".log"))
    return files


def prepare():
    n=int((E/"perun-count").read_text())
    relay.verify("e3/F2","e3/F3",*("e3/"+a for a in ARMS[:n]))
    shutil.copyfile(R/"ledger.json",E/"ledger-snapshot.json")
    files=entries(n)
    manifest=E/"bundle.sha256"
    manifest.write_text("".join(f"{relay.sha(f)}  {f}\n" for f in files))
    with tarfile.open(W/"out.tmp","w:gz",compresslevel=2) as archive:
        for f in files+[manifest]:
            assert f.is_file() and not f.is_symlink()
            archive.add(f,recursive=False)
    (W/"out.tmp").replace(W/"out")


def install():
    with tempfile.TemporaryDirectory(dir=W) as tmp:
        folder=Path(tmp)
        with tarfile.open(W/"in","r:gz") as archive:
            allowed=set(entries(8))|{E/"bundle.sha256"}
            seen=set()
            for item in archive:
                path=Path(item.name)
                assert path in allowed and path not in seen and item.isfile()
                seen.add(path)
                dest=folder/path
                dest.parent.mkdir(parents=True,exist_ok=True)
                with archive.extractfile(item) as src,dest.open("xb") as dst:
                    shutil.copyfileobj(src,dst)
        expected=entries(int((folder/E/"perun-count").read_text()))
        assert seen==set(expected)|{E/"bundle.sha256"}
        assert (folder/E/"bundle.sha256").read_text()=="".join(
            f"{relay.sha(folder/f)}  {f}\n" for f in expected)
        for f in expected+[E/"bundle.sha256"]:
            if f.exists():
                assert relay.sha(f)==relay.sha(folder/f)
            else:
                f.parent.mkdir(parents=True,exist_ok=True)
                (folder/f).replace(f)
        relay.verify("e3/bundle")


def main():
    role=sys.argv[1]
    assert role in ("perun","rtx")
    os.umask(0o077)
    W.mkdir(exist_ok=True,parents=True)
    relay.WORK=W
    relay.config=json.loads((R/"relay/access.json").read_text())
    relay.config["objects"][GROUP]=relay.config["objects"]["return"]
    lock=(W/"lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    relay.verify("e3/score")
    # Existing signed URLs expire 21 December, 17:24 UTC.
    while time.time()<1797873840:
        try:
            if role=="perun":
                if not (E/"F4.ok").exists():
                    jobs=json.loads((R/"ledger.json").read_text())
                    if any(j["state"] in {"FAILED","TIMEOUT","CANCELLED","OUT_OF_MEMORY","NODE_FAIL"}
                           for j in jobs.values()):
                        raise RuntimeError("Training or evaluation stopped. Inspect the Slurm log.")
                    time.sleep(60)
                    continue
                if not (W/(GROUP+".sent")).exists():
                    if not (W/"out").exists():
                        prepare()
                    relay.send(GROUP,W/"out","DONE")
                    (W/"out").unlink(missing_ok=True)
            else:
                if not (W/"receipt").exists():
                    receipt=relay.receive(GROUP,W/"in")
                    if receipt is None:
                        time.sleep(90)
                        continue
                    assert receipt["status"]=="DONE"
                    install()
                    relay.mark("receipt",json.dumps(receipt))
                    (W/"in").unlink(missing_ok=True)
                if not (W/(GROUP+".clean")).exists():
                    relay.cleanup(GROUP,json.loads((W/"receipt").read_text())["count"])
                relay.verify("e3/bundle")
                if not (E/"all.ok").exists():
                    subprocess.run(["bash","experiments/long_reasoning/rl_score.sh","RTX"],check=True)
            relay.log(role,"complete")
            return
        except relay.Retry as e:
            relay.log(str(e))
            time.sleep(90)
    raise RuntimeError("Relay signing window ended")


if __name__=="__main__":
    main()
