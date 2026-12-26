"""Remote-only transport for stop_v3. Run one copy per host from the project root."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import time

import requests
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

R = Path("runs/stop_v3")
WORK = R / "relay"
FORWARD = ("e0/reader.json", "e0/smoke/rollouts.jsonl", "dev/base/rollouts.jsonl",
           "dev/base/rollouts.sha256", "packages.txt", "model.txt")
BACK = ("e1", "dev/e1", "dev/e1.json", "dev/e1.cost.json", "perun-packages.txt", "ledger.json")
MANIFEST = {"forward": "handoff.sha256", "return": "return.sha256"}
TERMINAL = {"DONE", "HOLD", "FAILED", "CHECK_SUBMISSION"}


class Retry(Exception):
    pass


def log(*args):
    print(time.strftime("%FT%TZ", time.gmtime()), *args, flush=True)


def mark(name, value="ok"):
    path = WORK / name
    tmp = path.with_suffix(".tmp")
    tmp.write_text(value)
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(*files):
    subprocess.run(["sha256sum", "--quiet", "-c", *[R/(name+".sha256") for name in files]], check=True)


def request(group, method, index, data=None):
    url = config["objects"][group][method][index]
    try:
        response = requests.request(method, url, data=data, timeout=(15, 180), allow_redirects=False)
    except requests.RequestException:
        raise Retry(f"{group} {method} transport error") from None
    if response.status_code == 404 and method in ("get", "delete"):
        return None
    if response.status_code // 100 != 2:
        raise Retry(f"{group} {method} HTTP {response.status_code}")
    return response.content


def seal(group, index, payload):
    aes = AESGCM(bytes.fromhex(config["objects"][group]["key"]))
    nonce = os.urandom(12)
    return nonce + aes.encrypt(nonce, payload, f"{group}:{index}".encode())


def read_object(group, index):
    buf = request(group, "get", index)
    if buf is None:
        return None
    aes = AESGCM(bytes.fromhex(config["objects"][group]["key"]))
    return aes.decrypt(buf[:12], buf[12:], f"{group}:{index}".encode())


def send(group, path, status):
    chunk = config["chunk"]-64
    count = 0
    if path:
        count = (path.stat().st_size+chunk-1)//chunk
        assert count < len(config["objects"][group]["put"])
        with path.open("rb") as f:
            for i in range(count):
                request(group, "put", i, seal(group, i, f.read(chunk)))
    manifest = dict(count=count, sha256=sha(path) if path else None, status=status)
    request(group, "put", -1, seal(group, -1, json.dumps(manifest).encode()))
    mark(group+".sent", json.dumps(manifest))
    log(group, "uploaded", count, "encrypted parts", status)


def receive(group, path):
    raw = read_object(group, -1)
    if raw is None:
        return None
    manifest = json.loads(raw)
    n = manifest["count"]
    assert 0 <= n < len(config["objects"][group]["get"])
    if n:
        with path.open("wb") as out:
            for i in range(n):
                buf = read_object(group, i)
                if buf is None:
                    raise Retry("waiting for upload")
                out.write(buf)
        assert sha(path) == manifest["sha256"]
    return manifest


def cleanup(group, count):
    if config["objects"][group]["delete"]:
        for i in [*range(count), -1]:
            request(group, "delete", i)
    mark(group+".clean")


def pack(group, target):
    entries = FORWARD if group == "forward" else BACK
    files = []
    for entry in entries:
        path = R/entry
        assert path.exists()
        files.extend(sorted(f for f in path.rglob("*") if f.is_file()) if path.is_dir() else [path])
    manifest = R/MANIFEST[group]
    manifest.write_text("".join(f"{sha(f)}  {f}\n" for f in files))
    with tarfile.open(target, "w:gz", compresslevel=2) as archive:
        for f in files+[manifest]:
            assert f.is_file() and not f.is_symlink()
            archive.add(f, recursive=False)


def install(group, source):
    entries = FORWARD if group == "forward" else BACK
    allowed = set(entries) | {MANIFEST[group]}
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        staged = Path(tmp)
        seen = set()
        with tarfile.open(source, "r:gz") as archive:
            for item in archive:
                dest = Path(item.name)
                rel = str(dest.relative_to(R))
                assert item.isfile() and ".." not in dest.parts and dest not in seen
                assert rel in allowed or (group=="return" and rel.startswith(("e1/", "dev/e1/")))
                seen.add(dest)
                target = staged/dest
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(item) as src, target.open("xb") as out:
                    shutil.copyfileobj(src, out)
        assert all((staged/R/entry).exists() for entry in allowed)
        manifest = R/MANIFEST[group]
        subprocess.run(["sha256sum", "--quiet", "-c", manifest], cwd=staged, check=True)
        for f in seen:
            if f.exists():
                assert sha(f)==sha(staged/f), f"conflict: {f}"
        for f in sorted(seen-{manifest})+[manifest]:
            f.parent.mkdir(parents=True, exist_ok=True)
            if not f.exists():
                (staged/f).replace(f)
        verify(MANIFEST[group][:-7])
        if group=="forward":
            verify("dev/base/rollouts")


def ingest(group):
    receipt = WORK/(group+".received")
    if not receipt.exists():
        path = WORK/(group+".in")
        manifest = receive(group, path)
        if manifest is None:
            return None
        status = manifest["status"]
        assert status in TERMINAL | {"READY"}
        if status in ("DONE", "READY"):
            assert manifest["count"]
            install(group, path)
        mark(receipt.name, json.dumps(manifest))
        path.unlink(missing_ok=True)
        log(group, "verified", status)
    manifest = json.loads(receipt.read_text())
    if not (WORK/(group+".clean")).exists():
        cleanup(group, manifest["count"])
    return manifest["status"]


def publish(group, status):
    if (WORK/(group+".sent")).exists():
        return
    target = None
    if status in ("READY", "DONE"):
        target = WORK/(group+".tgz")
        if not target.exists():
            tmp = WORK/(group+".building")
            pack(group,tmp)
            tmp.replace(target)
    send(group,target,status)
    if target:
        target.unlink()


def step(role):
    if role=="rtx":
        if not (WORK/"forward.sent").exists():
            if not all((R/f).is_file() for f in ("e0/reader.sha256","dev/base/rollouts.sha256")):
                latest = (R/"logs/status").read_text().splitlines()[-1]
                if "failed" in latest:
                    publish("forward","FAILED")
                else:
                    log("waiting",latest)
                    return None
            else:
                verify("inputs","code","protocol","controller","e0/reader","dev/base/rollouts")
                publish("forward","READY")
        return ingest("return")
    if (WORK/"return.sent").exists():
        return json.loads((WORK/"return.sent").read_text())["status"]
    incoming = ingest("forward")
    if not incoming:
        log("waiting for RTX")
        return None
    if incoming=="FAILED":
        publish("return","FAILED")
        return "FAILED"
    result = subprocess.run(["python3","experiments/long_reasoning/submit.py"],
                            text=True,stdout=subprocess.PIPE)
    if result.returncode:
        raise Retry("Perun submission or accounting check failed")
    state = result.stdout.strip()
    log("Perun",state)
    if state=="WAIT":
        return None
    assert state in TERMINAL
    publish("return", state)
    return state


def probe(role):
    # Exercise both directions with incompressible data crossing a chunk boundary.
    path = WORK/"roundtrip"
    if role=="rtx":
        with path.open("wb") as f:
            f.write(os.urandom(config["chunk"]+4096))
        send("ping",path,"TEST")
    group = "pong" if role=="rtx" else "ping"
    for _ in range(90):
        manifest = receive(group,WORK/"probe.in")
        if manifest:
            break
        time.sleep(2)
    assert manifest and manifest["count"]==2
    if role=="perun":
        send("pong",WORK/"probe.in","TEST")
    else:
        assert sha(path)==sha(WORK/"probe.in")
        path.unlink()
    cleanup(group,manifest["count"])
    (WORK/"probe.in").unlink()
    log(role,"round-trip check passed")


if __name__=="__main__":
    os.umask(0o077)
    parser=argparse.ArgumentParser()
    parser.add_argument("role",choices=("rtx","perun"))
    parser.add_argument("--probe",action="store_true")
    args=parser.parse_args()
    WORK.mkdir(exist_ok=True)
    lock=(WORK/"worker.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    config=json.loads((WORK/"access.json").read_text())
    if args.probe:
        probe(args.role)
    else:
        while time.time()<config["expiry"]:
            try:
                status=step(args.role)
                if status:
                    mark("status",status)
                    log("finished",status)
                    break
            except Retry as exc:
                log("retrying",str(exc))
            time.sleep(120)
        else:
            log("signed access expired")
            raise SystemExit(1)
