#!/usr/bin/env python3
"""Runs the study "Does Settle hold on long reasoning?" (PREREGISTRATION.md) on as few cards as keep busy.

    source .venv/bin/activate
    python chains/settle.py plan                              # hours and cards per stage; starts nothing
    python chains/settle.py prepare                           # downloads and question pools: needs no card, so rent none yet
    python stopping/settle_test.py                            # must end with ALL OK; the stages below do not start without
    SMOKE=1 python chains/settle.py all --cards 0             # then: everything once with tiny numbers, one card
    nohup python chains/settle.py check --cards 0 >> settle.log 2>&1 &          # 1 card
    nohup python chains/settle.py bank  --cards 0 >> settle.log 2>&1 &          # 1 card (a second one would stand idle for a third)
        -> put the two SHA-256 it prints into PREREGISTRATION.md, commit, push
    nohup python chains/settle.py study --cards 0,1 >> settle.log 2>&1 &        # 2 cards, 3 when in a hurry
    nohup python chains/settle.py more  --cards 0 >> settle.log 2>&1 &          # only if the verdict is UNDECIDED

Stages end on their own and hold no card afterwards: give the cards back between them.

    check   the machine; every model loads; where the model closes; which forced form; Settle's own result on MATH-500 (the gate)
    bank    240 new test questions, 500 training questions with two short chains, their labels (the second gate)
    study   three trained seeds, ConfSFT, two fixed caps, a weaker stop weight, a brief prompt, the signal, the verdict
    more    120 more long questions, one last look

A failed gate: find the fault, note it in PREREGISTRATION.md, then ATTEMPT=2 python chains/settle.py check ... (3 at most).
The repeat trains and measures anew in its own files.

How cards are kept busy: every job needs one card for at most about three and a half hours; a free card takes the job with the
longest work behind it; grading, judging and filtering never hold a card; a question is screened only as far as its place in the
list needs it; long replies are started first. When fewer card jobs are left than cards, this says which card is free for good.

Safe to stop (Ctrl-C, kill) and start again with the same command: finished jobs are skipped, a job stopped halfway
goes on from its last stored reply (those being written are lost) or its last 25 updates. A job that fails is tried once
more; then nothing new starts and the log's end is shown. A card job that finishes nothing for an hour counts as hung and is
stopped, any other job after three hours of silence.

Every finished job leaves a fingerprint of its command, the registered numbers, the models, the code it runs and the jobs it
builds on. When one no longer fits, the results are of another version: nothing starts. Then either use a new SETTLE_ROOT and
SETTLE_CKPT, or, when the change cannot matter, --accept "why": it is written to <root>/accepted.tsv and printed with the
verdict. Reports cost nothing and are simply made again.

Files: <root>/done/<job>, <root>/logs/<job>.log, <root>/ledger.tsv (card hours really used). <root> is runs/settle, or
runs/settle_smoke with SMOKE=1. In a smoke run one generation and one training are killed on purpose and must go on.
"""

import argparse
import collections
import datetime
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from stopping import settle_common as c  # noqa: E402

SILENT = {"card": 60 * 60}
SILENT_ELSE = 3 * 60 * 60
ONLINE = ("avoid", "pools.train", "pools.test")         # the only jobs that may use the network
STAGES = ("check", "bank", "study", "more")


class Job:
    """kind: "card" (one GPU), "cpu", or "judge" (runs programs: one at a time, only with enough free cores)."""

    def __init__(self, stage, name, kind, needs, hours, *command):
        self.stage, self.name, self.kind, self.needs, self.hours = stage, name, kind, needs.split(), hours
        self.command = [str(x) for x in command]


def jobs():
    """Every job of the study. Hours are estimates (4B: about 5 M generated tokens per card hour)."""
    p, r, k, again = c.PLAN, c.ROOT, c.CKPT, c.TRY
    lists = r / "lists"
    listed, table = [], {}

    def add(stage, name, kind, needs, hours, script, *arguments):
        job = Job(stage, name, kind, needs, hours, f"stopping/{script}.py", *arguments)
        assert name not in table and all(n in table for n in job.needs), name
        table[name] = job
        listed.append(job)

    def replies(stage, name, needs, hours, data, out, sampling, cap, *more):
        add(stage, name, "card", needs, hours, "settle_generate", "--data", data, "--out", out, "--sampling", sampling, "--cap", cap, *more)

    def graded(stage, name, data, out, kind="judge"):
        add(stage, f"{name}.grades", kind, name, 0.2, "settle_grade", "--data", data, "--replies", out)

    def rounds(stage, kind, after, hours, purpose, sampling, cap, grading=True):
        """Screening in turns: which questions, their replies, the grades; then the list."""
        last = after
        for n, h in enumerate(hours, 1):
            # empty places of multiple choice go to mathematics and code, which need two more rounds to fill them
            end = ["--last"] if n == len(hours) else ["--last", "choice"] if purpose == "screen" and n == len(hours) - 2 else []
            add(stage, f"{kind}.round{n}", "cpu", last, 0.01, "settle_lists", "round", kind, n, *end)
            replies(stage, f"{kind}.screen{n}", f"{kind}.round{n}", h, r / kind / f"round{n}.jsonl", r / kind / "replies.jsonl",
                    sampling, cap, "--purpose", purpose)
            last = f"{kind}.screen{n}"
            if grading:
                graded(stage, last, r / kind / "candidates.jsonl", r / kind / "replies.jsonl", "cpu" if kind == "rep" else "judge")
                last += ".grades"
        add(stage, f"{kind}.list", "cpu", last, 0.01, "settle_lists", "final", kind)

    # ---- check
    add("check", "avoid", "cpu", "", 0.05, "settle_lists", "avoid")
    add("check", "pools.train", "cpu", "avoid", 0.05, "settle_lists", "pools", "train")
    add("check", "pools.test", "judge", "avoid", 0.7, "settle_lists", "pools", "test")
    add("check", "machine", "card", "avoid", 0.15, "settle_train", "--measure", p["cap_train"])
    add("check", "probe", "cpu", "pools.train", 0.02, "settle_lists", "probe")
    replies("check", "probe.replies", "probe", 0.4, r / "probe/questions.jsonl", r / "probe/replies.jsonl", "test", p["cap_train"], "--purpose", "probe")         # with the earlier calibration there is nothing to generate
    replies("check", "load", "probe", 0.05, r / "probe/load.jsonl", r / "probe/confsft.jsonl", "test", 256, "--purpose", "probe",
            "--model", c.CONFSFT[0], "--revision", c.CONFSFT[1])        # the one foreign model: does it load with our tokenizer?
    add("check", "where", "cpu", "probe.replies", 0.02, "settle_labels", "where")
    add("check", "form", "card", "probe.replies", 0.1, "settle_labels", "form")
    rounds("check", "rep", "pools.train load", (0.7, 1.4, 0.6, 0.2, 0.0), "train", "train", p["cap_train"])
    rep = f"rep{again}"
    add("check", f"{rep}.read", "card", "rep.list form", 0.5, "settle_labels", "read", "--data", lists / "rep.jsonl", "--replies", r / "rep/replies.jsonl", "--out", r / rep)
    add("check", f"{rep}.label", "cpu", f"{rep}.read", 0.1, "settle_labels", "label", "--data", lists / "rep.jsonl", "--out", r / rep)
    add("check", f"{rep}.train", "card", f"{rep}.label", 1.0, "settle_train", "--data", lists / "rep.jsonl", "--replies", r / "rep/replies.jsonl",
        "--samples", p["rep"]["rollouts"], "--labels", r / rep / "labels.jsonl", "--out", k / rep, "--seed", 0)
    for name, needs, hours, more in (("base", "avoid form", 2.0, ()), (rep, f"{rep}.train", 1.3, ("--model", k / rep / "merged"))):
        replies("check", f"math500.{name}", needs, hours, r / "math500.jsonl", r / f"math500/{name}.jsonl", "math500", p["cap_math500"],
                "--samples", p["math500_samples"], "--force-capped", *more)
        graded("check", f"math500.{name}", r / "math500.jsonl", r / f"math500/{name}.jsonl", "cpu")
    add("check", f"gate{again}", "cpu", f"math500.base.grades math500.{rep}.grades where", 0.02, "settle_report", "gate")

    # ---- bank
    add("bank", "gate.passed", "cpu", f"gate{again} pools.test", 0.01, "settle_report", "ready", "--gate-only")
    rounds("bank", "test", "gate.passed", (2.0, 2.0, 0.6, 0.3, 0.1, 0.0), "screen", "test", p["cap_test"])
    rounds("bank", "train", "gate.passed", (1.2, 0.4, 0.2), "train", "train", p["cap_train"], grading=False)
    of_train = ("--data", lists / "train.jsonl", "--replies", r / "train/replies.jsonl")
    add("bank", "train.grades", "judge", "train.list", 0.1, "settle_grade", *of_train)
    add("bank", "train.read", "card", "train.list", 1.0, "settle_labels", "read", *of_train, "--out", r / "train")
    add("bank", "train.label", "judge", "train.read", 0.4, "settle_labels", "label", "--data", lists / "train.jsonl", "--out", r / "train")
    add("bank", "train.fresh", "card", "train.label", 0.4, "settle_labels", "fresh", *of_train, "--out", r / "train", "--trained")
    graded("bank", "train.fresh", lists / "train.jsonl", r / "train/fresh.jsonl")
    add("bank", "labels.check", "cpu", "train.fresh.grades train.grades", 0.01, "settle_report", "labels", "--train")
    add("bank", "test.disjoint", "cpu", "test.list train.list", 0.05, "settle_lists", "disjoint", "test")

    # ---- study
    add("study", "registered", "cpu", "test.disjoint labels.check", 0.01, "settle_report", "ready")
    half = p["base_samples"] // 2
    scored = ["base="]

    def arms(stage, kind, needs, scale, extra):
        """The generation arms on one test list. extra: hours for the long questions the base never solved in screening."""
        data, tail = lists / f"{kind}.jsonl", "" if kind == "test" else ".more"
        for name, first in (("base_a", 0), ("base_b", half)):
            replies(stage, name + tail, needs, 3.4 * scale + (extra if first == 0 else 0), data, r / kind / f"{name}.jsonl", "test", p["cap_test"], "--samples", half, "--first-sample", first)
            graded(stage, name + tail, data, r / kind / f"{name}.jsonl")
        for s in p["seeds"]:
            replies(stage, f"s{s}{tail}", f"{needs} t{s}", 2.6 * scale + extra, data, r / kind / f"s{s}.jsonl", "test", p["cap_test"],
                    "--samples", p["samples"], "--model", k / f"s{s}/merged")
            graded(stage, f"s{s}{tail}", data, r / kind / f"s{s}.jsonl")

    trained = (*of_train, "--samples", p["train"]["rollouts"], "--labels", r / "train/labels.jsonl")
    for s in p["seeds"]:
        add("study", f"t{s}", "card", "registered", 1.0, "settle_train", *trained, "--out", k / f"s{s}", "--seed", s)
        scored.append(f"s{s}={k / f's{s}/merged'}")
    arms("study", "test", "registered", 1.0, 0.3)
    data = lists / "test.jsonl"
    replies("study", "confsft", "registered", 3.3, data, r / "test/confsft.jsonl", "test", p["cap_test"], "--samples", p["samples"],
            "--model", c.CONFSFT[0], "--revision", c.CONFSFT[1])
    graded("study", "confsft", data, r / "test/confsft.jsonl")
    add("study", "t.weak", "card", "registered", 1.0, "settle_train", *trained, "--out", k / "weak", "--seed", 0, "--stop-weight", p["weak"])
    for name, needs, more in (("weak", "t.weak", ("--model", k / "weak/merged")), ("brief", "registered", ("--concise",))):      # the side arms
        replies("study", name, needs, 1.6, data, r / f"test/{name}.jsonl", "test", p["cap_test"], "--samples", p["side_samples"], "--bucket", "8-32k", *more)
        graded("study", name, data, r / f"test/{name}.jsonl")
    scored.append("confsft=" + "@".join(c.CONFSFT))
    of_base = ("--data", data, "--replies", r / "test/base_a.jsonl")
    add("study", "test.read", "card", "base_a", 1.3, "settle_labels", "read", *of_base, "--out", r / "test", "--bucket", "8-32k", "--samples", p["signal_samples"])
    add("study", "test.label", "judge", "test.read", 0.6, "settle_labels", "label", "--data", data, "--out", r / "test")
    add("study", "test.fresh", "card", "test.label", 0.4, "settle_labels", "fresh", *of_base, "--out", r / "test")
    graded("study", "test.fresh", data, r / "test/fresh.jsonl")
    states = [f"s{s}" for s in p["seeds"]]
    add("study", "score", "card", " ".join(["test.label"] + [f"t{s}" for s in p["seeds"]]), 0.9, "settle_score", *of_base,
        "--labels", r / "test/labels.jsonl", "--out", r / "test/scores", *scored)
    graded_ = " ".join(f"{n}.grades" for n in states)
    for name, at in (("cap", "token"), ("cap_paragraph", "paragraph")):
        add("study", name, "card", f"base_a base_b {graded_}", 0.8, "settle_cap", "--data", data, "--base", r / "test/base_a.jsonl", r / "test/base_b.jsonl",
            "--state", *(r / f"test/{n}.grades.jsonl" for n in states), "--out", r / f"test/{name}.jsonl", "--at", at)
        graded("study", name, data, r / f"test/{name}.jsonl")
    add("study", "labels.report", "cpu", "test.fresh.grades base_a.grades train.fresh.grades train.grades", 0.01, "settle_report", "labels")
    add("study", "verdict", "cpu", f"base_a.grades base_b.grades {graded_} confsft.grades weak.grades brief.grades "
        "cap.grades cap_paragraph.grades score labels.report", 0.05, "settle_report", "verdict")

    # ---- more
    rounds("more", "test2", "verdict", (2.4, 2.4, 0.6, 0.3, 0.1, 0.0), "screen", "test", p["cap_test"])
    add("more", "test2.disjoint", "cpu", "test2.list", 0.05, "settle_lists", "disjoint", "test2")
    arms("more", "test2", "test2.disjoint", 0.75, 0)
    both = [r / kind for kind in ("test", "test2")]
    add("more", "both", "cpu", "test2.disjoint", 0.01, "settle_lists", "join")
    for name, at in (("cap", "token"), ("cap_paragraph", "paragraph")):
        add("more", f"{name}.more", "card", " ".join(["both", "base_a.more", "base_b.more"] + [f"{n}.more.grades" for n in states]), 0.8, "settle_cap",
            "--data", *(lists / f"{n}.jsonl" for n in ("test", "test2")), "--base", *(f / f"base_{x}.jsonl" for f in both for x in "ab"),
            "--state", *(f / f"{n}.grades.jsonl" for f in both for n in states), "--out", r / f"test2/{name}.jsonl", "--at", at,
            "--seen", r / f"test/{name}.tries.jsonl")          # the short buckets have nothing new: their cut replies are used again
        graded("more", f"{name}.more", lists / "both.jsonl", r / f"test2/{name}.jsonl")
    add("more", "verdict.more", "cpu", " ".join(["base_a.more.grades", "base_b.more.grades", "cap.more.grades", "cap_paragraph.more.grades"] + [f"{n}.more.grades" for n in states]),
        0.05, "settle_report", "verdict", "--second")
    return listed


def files_of(script):
    """The script and every file of this repository it imports or runs, as program text."""
    found, open_ = {}, [HERE / script]
    while open_:
        path = open_.pop()
        if path in found or not path.exists():
            continue
        found[path] = c.program(path)
        source = path.read_text(encoding="utf-8")
        names = [(a, n.split(" as ")[0].strip()) for a, many in re.findall(r"from (stopping|evaluation) import ([\w, ]+)", source) for n in many.split(",")]
        names += re.findall(r"from (stopping|evaluation)\.(\w+) import", source)
        open_ += [HERE / a / f"{n}.py" for a, n in names]
        open_ += [path.with_name(f"{n}.py") for n in re.findall(r"^\s*from (\w+) import", source, re.M)]          # inside the sandbox
        open_ += [HERE / a / n for n in re.findall(r'"(\w+\.py)"', source) for a in ("stopping", "evaluation")]     # run as a program
    return [[path.relative_to(HERE).as_posix(), text] for path, text in sorted(found.items())]


def libraries():
    """Versions of what the results come from besides this repository."""
    from importlib import metadata
    found = {"python": "%d.%d" % sys.version_info[:2]}
    for name in ("torch", "vllm", "transformers", "tokenizers", "peft", "numpy", "math-verify", "antlr4-python3-runtime"):
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = None
    return found


def code_print(reports=True):
    """Fingerprint of everything the study runs: this file, every script and what they import, the libraries. Without the
    reports: a corrected table needs the tests again, but no new smoke run."""
    texts = {name: text for script in {j.command[0] for j in jobs()} | {"stopping/settle_test.py"} for name, text in files_of(script)}
    texts["chains/settle.py"] = c.program(HERE / "chains/settle.py")
    if not reports:
        del texts["stopping/settle_report.py"], texts["stopping/settle_test.py"]
    return c.fingerprint(sorted(texts.items()), libraries())


RECEIPTS = {"settle_tests.json": ("python stopping/settle_test.py", True), "settle_smoke.json": ("SMOKE=1 python chains/settle.py all --cards 0", False)}


def machine():
    """What of the machine can change whether the code works: its cards and their driver. (CUDA is part of torch's version.)"""
    try:
        found = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.TimeoutExpired):
        found = ""
    return sorted({line.strip() for line in found.splitlines() if line.strip()})


def receipt(name):
    import platform
    c.write_rows(HERE / "runs" / name, [{"code": code_print(RECEIPTS[name][1]), "model": c.MODEL, "machine": machine(), "host": platform.node(), "libraries": libraries(),
                                         "commit": commit(), "when": f"{datetime.datetime.now():%Y-%m-%d %H:%M}"}])


def tested():
    """Registered: the tests and the smoke run pass before the first real job - with this very code."""
    for name, (command, reports) in RECEIPTS.items():
        path = HERE / "runs" / name
        found = json.loads(path.read_text()) if path.exists() else {}
        if found.get("code") != code_print(reports) or found.get("machine") != machine() or (not reports and found.get("model") != c.MODEL):
            raise SystemExit(f"{'not run yet' if not found else 'run with other code, libraries, cards, driver or model'}: {command}\nIt has to pass with the code that is here now, on this kind of machine.")


def outputs(job):
    """The files a job leaves for others, each followed by the note of what it was made with (settle_common.claim)."""
    return [p for path in results(job) if path for p in (path, Path(f"{path}.made.json"))]


def results(job):
    script, at = Path(job.command[0]).stem, {job.command[i]: job.command[i + 1] for i in range(len(job.command) - 1) if job.command[i].startswith("--")}
    out = Path(at["--out"]) if "--out" in at else None
    if script == "settle_generate":
        return [out] + ([Path(str(out)[:-len(".jsonl")] + ".forced.jsonl")] if "--force-capped" in job.command else [])
    if script == "settle_grade":
        return [Path(at["--replies"][:-len(".jsonl")] + ".grades.jsonl")]
    if script == "settle_cap":
        return [out, *(Path(str(out)[:-len(".jsonl")] + end) for end in (".budget.json", ".tries.jsonl"))]
    if script == "settle_report":           # small files, but later stages decide by them
        what, second = job.command[1], "--second" in job.command
        look = "second_look" if second else "first_look"
        names = {"gate": [f"gate{c.TRY}.json"], "ready": [] if "--gate-only" in job.command else ["registered.json"], "verdict": [f"{look}.json", f"{look}.md"],
                 "labels": ["labels.check.json", "labels.train.md"] if "--train" in job.command else ["labels.md"]}[what]
        return [c.ROOT / n for n in names]
    if script == "settle_score":
        return [out / f"{x.split('=')[0]}.jsonl" for x in job.command if "=" in x]
    if script == "settle_train":
        return sorted((out / "merged").glob("*")) + [out / "done.json"] if out else []
    if script == "settle_labels":
        return {"where": [c.ROOT / "where.txt"], "form": [c.ROOT / "form.json", c.ROOT / "form.places.jsonl"], "read": [out and out / "reads.jsonl"],
                "label": [out and out / "labels.jsonl", out and out / "verdicts.jsonl"], "fresh": [out and out / "fresh.jsonl"]}[job.command[1]]
    if script == "settle_lists":
        what, kind = job.command[1], (job.command[2:] + [""])[0]
        lists = c.ROOT / "lists"
        return {"avoid": [c.ROOT / "math500.jsonl", c.ROOT / "avoid_aime.jsonl"], "probe": [c.ROOT / "probe" / f"{n}.jsonl" for n in ("questions", "load", "calibration")],
                "pools": [c.ROOT / k / "candidates.jsonl" for k in (("train", "rep") if kind == "train" else ("test", "test2"))] + ([] if kind == "train" else [c.ROOT / "avoid.json"]),
                "round": [c.ROOT / kind / f"round{job.command[3] if len(job.command) > 3 else ''}.jsonl"],
                "final": [lists / f"{kind}.jsonl", lists / f"{kind}.shares.json", lists / f"{kind}.empty.json"],
                "disjoint": [c.ROOT / f"disjoint.{kind}.json"], "join": [lists / "both.jsonl"]}[what]
    return []


def sample_of(path, size):
    """SHA-256 of the first `size` bytes: all of the file, weights too, or all that one job had written of it."""
    import hashlib
    found, left = hashlib.sha256(), size
    with path.open("rb") as stream:
        while left > 0 and (block := stream.read(min(left, 2 ** 22))):
            found.update(block)
            left -= len(block)
    return found.hexdigest()


FINAL = ("second_look.json", "second_look.md")          # written by the last screening when it ends the study


def manifest(job, ended=False):
    files = outputs(job) + ([c.ROOT / n for n in FINAL] if ended and job.name == "test2.list" else [])
    return {str(p): [p.stat().st_size, sample_of(p, p.stat().st_size)] for p in files if p.is_file()}


def altered(listed, marker):
    """Results of finished jobs that are gone or no longer what they were. A file that several jobs add to (the rounds of a
    screening) may be longer than one of them left it, never different."""
    from concurrent.futures import ThreadPoolExecutor
    writers = collections.Counter(p for job in listed for p in {str(x) for x in outputs(job)})
    known = [(job.name, *x) for job in listed for note in [marker(job.name)] if note.get("state") in ("done", "ended") for x in note.get("files", {}).items()]

    def wrong(entry):
        name, (size, digest) = entry[1:]
        path = Path(name)
        return not path.is_file() or path.stat().st_size < size or (writers[name] <= 1 and path.stat().st_size != size) or sample_of(path, size) != digest
    with ThreadPoolExecutor(4) as pool:         # five trained models are some 40 GB
        return [f"{entry[1]} ({entry[0]})" for entry, bad in zip(known, pool.map(wrong, known)) if bad]


def report(job):
    return job.command[0].endswith("settle_report.py")


def fingerprints(listed):
    """job name -> what its result depends on. Reports pass on what they build on, not their own code: a corrected table
    does not make the replies behind it old."""
    code, own, passed, with_ = {}, {}, {}, libraries()
    for job in listed:
        script = job.command[0]
        if script not in code:
            code[script] = c.fingerprint(files_of(script))
        below = [passed[n] for n in job.needs]
        own[job.name] = c.fingerprint(job.command, code[script], c.PLAN, c.SAMPLING, c.MODEL, c.MODEL_REVISION, with_, below)
        passed[job.name] = c.fingerprint(below) if report(job) else own[job.name]
    return own


def behind(listed):
    """job name -> hours of the longest chain of work that starts with it."""
    after = collections.defaultdict(list)
    for job in listed:
        for need in job.needs:
            after[need].append(job)
    hours = {}
    for job in reversed(listed):            # needs always come first in the list
        hours[job.name] = job.hours + max((hours[j.name] for j in after[job.name]), default=0)
    return hours


def simulate(listed, cards, tight=False):
    """(wall-clock hours, card hours used) of a stage on that many cards, with the rules of Runner.fits. tight: too few cores,
    so cards and judge take turns."""
    rank, names = behind(listed), {j.name for j in listed}
    done, running, now, used, waiting = set(), [], 0.0, 0.0, list(listed)
    while waiting or running:
        for job in sorted(waiting, key=lambda j: -rank[j.name]):
            busy = [j.kind for _, j in running]
            free = (busy.count("card") < cards and not (tight and "judge" in busy) if job.kind == "card"
                    else busy.count("judge") < 1 and not (tight and "card" in busy) if job.kind == "judge" else busy.count("cpu") < 2)
            if free and all(n in done or n not in names for n in job.needs):
                waiting.remove(job)
                running.append((now + job.hours + (0.05 if job.kind == "card" else 0), job))      # loading the model
                used += job.hours + 0.05 if job.kind == "card" else 0
        running.sort(key=lambda x: x[0])
        now, job = running.pop(0)
        done.add(job.name)
    return now, used


def show_plan():
    print("Estimates, not measurements. Used = card hours of work; idle = share of the held card hours with no work.\n")
    print(f"{'stage':7}{'used':>7}   " + "".join(f"{n} card{'s' if n > 1 else ' '}: hours, idle   " for n in (1, 2, 3, 4)))
    total = 0
    for stage in STAGES:
        mine = [j for j in jobs() if j.stage == stage]
        cells = [simulate(mine, n) for n in (1, 2, 3, 4)]
        total += cells[0][1] if stage != "more" else 0
        print(f"{stage:7}{cells[0][1]:6.1f}h   " + "".join(f"{wall:9.1f}h {100 * (1 - used / wall / n):4.0f}%        " for n, (wall, used) in enumerate(cells, 1)))
    study = [j for j in jobs() if j.stage == "study"]
    print(f"\ntogether without \"more\": {total:.0f} card hours of work")
    print(f"With fewer than {4 * 2 + 4} cores, judging programs and working cards take turns: \"study\" on 2 cards then lasts {simulate(study, 2, True)[0]:.1f} h "
          f"instead of {simulate(study, 2)[0]:.1f} h.")
    print("Most uncertain: screening, which ends when enough long questions are found. If every candidate of the first look were needed and every reply ran to the "
          "cap, it alone would take about 20 h instead of 5.")


# ---- running -------------------------------------------------------------------------------------------------

def stamp(message):
    print(f"[{datetime.datetime.now():%m-%d %H:%M:%S}] {message}", flush=True)


def cores():
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)


def stop_group(process):
    """The job and everything it started: an engine left behind keeps the card's memory."""
    for how, wait in ((signal.SIGTERM, 20), (getattr(signal, "SIGKILL", signal.SIGTERM), 20)):
        try:
            os.killpg(process.pid, how)
        except (ProcessLookupError, PermissionError):
            pass
        try:
            process.wait(wait)
        except subprocess.TimeoutExpired:
            continue


class Runner:
    DRILL = {"base_a": lambda: len(c.read_rows(c.ROOT / "test/base_a.jsonl")) >= 3,
             "t0": lambda: (c.CKPT / "s0/state.pt").exists()}

    def __init__(self, stages, cards, reason=None, only=None):
        self.all = jobs()
        self.mine = [j for j in self.all if j.stage in stages and (only is None or j.name in only)]
        self.cards, self.free = cards, list(cards)
        self.tight = cores() - 4 * len(cards) < 4       # too few cores to judge programs beside working cards
        self.rank = behind(self.mine)
        self.running, self.tries, self.failed, self.ended, self.released = {}, collections.Counter(), None, None, set()
        self.drills = dict(self.DRILL) if c.SMOKE else {}
        for name in ("done", "logs"):
            (c.ROOT / name).mkdir(parents=True, exist_ok=True)
        self.prints = fingerprints(self.all)
        self.accept(reason)
        self.intact(self.all)

    def intact(self, listed):
        wrong = altered(listed, self.marker)
        if wrong:
            raise SystemExit(f"results of finished jobs are gone or were changed afterwards: {', '.join(wrong[:8])}{' ...' if len(wrong) > 8 else ''}\n"
                             "Put them back, or start in new folders (SETTLE_ROOT, SETTLE_CKPT): what was built on them would not fit any more.")

    def marker(self, name):
        path = c.ROOT / "done" / name
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def mark(self, name, state, **more):
        c.write_rows(c.ROOT / "done" / name, [{"state": state, "fingerprint": self.prints[name], "commit": commit(), **more}])

    def done(self, name):
        return self.marker(name).get("state") == "done"

    def accept(self, reason):
        """Results of another version are used again only for a reason that stays on record."""
        old = [j for j in self.all if self.marker(j.name) and self.marker(j.name)["fingerprint"] != self.prints[j.name]]
        for job in [j for j in old if report(j)]:
            (c.ROOT / "done" / job.name).unlink()
            if job not in self.mine:
                self.mine.insert(0, job)        # made again in this stage
        self.mine.sort(key=self.all.index)
        self.rank = behind(self.mine)
        old = [j.name for j in old if not report(j)]
        if not old:
            return
        if not reason:
            raise SystemExit(f"{len(old)} jobs were done with other code, settings or models than the ones here now: {', '.join(old[:12])}{' ...' if len(old) > 12 else ''}\n"
                             "Start in new folders (SETTLE_ROOT, SETTLE_CKPT), or, if the change cannot matter for them, start again with --accept \"why\"."
                             + (f" A smoke run: just delete {c.ROOT} and {c.CKPT}." if c.SMOKE else ""))
        with (c.ROOT / "accepted.tsv").open("a", encoding="utf-8") as stream:
            for name in old:
                before = self.marker(name)
                stream.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M}\t{name}\tmade at {before.get('commit')}, used at {commit()}\t{reason}\n")
                self.mark(name, before["state"], hours=before.get("hours"), files=before.get("files", {}), accepted=reason)
        stamp(f"{len(old)} jobs of another version accepted: {reason}")

    def log(self, job):
        return c.ROOT / "logs" / f"{job.name}.log"

    def fits(self, job):
        # programs judged on a machine without free cores fail for lack of time: there, cards and judge take turns
        kinds = [j.kind for j, *_ in self.running.values()]
        if job.kind == "card":
            return bool(self.free) and not (self.tight and "judge" in kinds)
        if job.kind == "judge":
            return "judge" not in kinds and not (self.tight and "card" in kinds)
        return kinds.count("cpu") < 2

    def start(self, job):
        self.intact([j for j in self.all if report(j)])         # what decides whether this job may run
        environment = dict(os.environ, PYTHONUNBUFFERED="1", VLLM_USE_FLASHINFER_SAMPLER="0", BASE_MODEL=c.MODEL, ATTEMPT=str(c.ATTEMPT))
        if job.name not in ONLINE:
            environment.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
        command, card = [sys.executable] + job.command, None
        if job.kind == "card":
            card = self.free.pop(0)
            environment["CUDA_VISIBLE_DEVICES"] = card
            command = ["bash", "-c", 'source chains/gpu_wait.sh; settle || exit 75; exec "$@"', "job"] + command
        else:
            environment["CUDA_VISIBLE_DEVICES"] = ""
            # four cores stay free for every card, working now or not: one may start while this runs
            environment.setdefault("JUDGE_WORKERS", str(max(2, min(12, cores() - (0 if self.tight else 4 * len(self.cards))))))
        self.tries[job.name] += 1
        self.mark(job.name, "started")
        stream = self.log(job).open("ab")
        process = subprocess.Popen(command, cwd=HERE, env=environment, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        stream.close()
        self.running[job.name] = (job, process, card, time.time())
        stamp(f"{job.name} start{f' (card {card})' if card is not None else ''}")

    def end(self, name, code, note=""):
        job, _, card, started = self.running.pop(name)
        hours = (time.time() - started) / 3600
        if card is not None:
            self.free.append(card)
        with (c.ROOT / "ledger.tsv").open("a", encoding="utf-8") as stream:
            stream.write("\t".join(map(str, (f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}", job.stage, name, job.kind, f"{hours:.3f}", code, note))) + "\n")
        return job, hours

    def check(self, name):
        job, process, _, started = self.running[name]
        code = process.poll()
        if code is None and name in self.drills and self.drills[name]():
            stop_group(process)
            del self.drills[name]
            self.end(name, "killed", "drill")
            self.tries[name] -= 1
            return stamp(f"{name}: killed on purpose (smoke run), it has to go on where it was")
        silent = code is None and time.time() - max(started, self.log(job).stat().st_mtime) > SILENT.get(job.kind, SILENT_ELSE)
        if code is None and not silent:
            return
        if silent:
            stop_group(process)
            code = "silent"
        job, hours = self.end(name, code)
        if code == 0:
            self.mark(name, "done", hours=round(hours, 3), files=manifest(job))
            last = [line for line in self.log(job).read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()][-1:]
            stamp(f"{name} done in {60 * hours:.0f} min{': ' + last[0][:160] if last and job.kind != 'card' else ''}")
        elif code == c.ENDS:
            self.mark(name, "ended", hours=round(hours, 3), files=manifest(job, ended=True))
            self.ended = name
        elif self.tries[name] < 2:
            stamp(f"{name}: ended with {code}, trying once more ({self.log(job)})")
        else:
            self.failed = name

    def idle_cards(self):
        """Says once for each card that no job of this stage will need it any more."""
        left = sum(j.kind == "card" and not self.done(j.name) for j in self.mine)
        for card in self.free[:max(0, len(self.cards) - len(self.released) - left)]:
            self.released.add(card)
            self.free.remove(card)
            stamp(f"card {card} is not needed any more in this stage")

    def run(self):
        """True when the stage is finished, False when the study's own rules end it here."""
        missing = [n for j in self.mine for n in j.needs if not self.done(n) and n not in {x.name for x in self.mine}]
        if missing:
            raise SystemExit(f"an earlier stage is not finished: {', '.join(sorted(set(missing)))}")
        try:
            while True:
                waiting = [j for j in self.mine if not self.done(j.name) and j.name not in self.running]
                if not self.failed and not self.ended:
                    for job in sorted(waiting, key=lambda j: -self.rank[j.name]):
                        if all(self.done(n) for n in job.needs) and self.fits(job):
                            self.start(job)
                if not self.running:
                    if waiting and not self.failed and not self.ended:
                        raise SystemExit(f"nothing runs and nothing can start, but these are not done: {', '.join(j.name for j in waiting)}")
                    break
                time.sleep(1 if c.SMOKE else 5)
                for name in list(self.running):
                    self.check(name)
                self.idle_cards()
        except BaseException:
            for _, process, *_ in self.running.values():
                stop_group(process)
            raise
        if self.failed:
            job = next(j for j in self.mine if j.name == self.failed)
            stamp(f"STOPPED: {self.failed} failed twice. The end of {self.log(job)}:")
            print("\n".join(self.log(job).read_text(encoding="utf-8", errors="replace").splitlines()[-15:]))
            raise SystemExit(1)
        if self.ended:
            log = self.log(next(j for j in self.mine if j.name == self.ended)).read_text(encoding="utf-8", errors="replace").splitlines()
            stamp(f"THE STUDY ENDS HERE, by its registered rules ({self.ended}): {log[-1] if log else ''}")
        return not self.ended


def ledger():
    """Card hours used so far, per stage, failed and killed tries included."""
    path, table = c.ROOT / "ledger.tsv", collections.Counter()
    for line in path.read_text(encoding="utf-8").splitlines() if path.exists() else []:
        fields = line.split("\t")
        if fields[3] == "card":
            table[fields[1]] += float(fields[4])
    return ", ".join(f"{s} {table[s]:.1f} h" for s in STAGES if table[s]) + f"; together {sum(table.values()):.1f} h"


def commit():
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=HERE).stdout.strip()


def attempt():
    """The number of this replication, kept in <root>/attempt; a repeat needs a failed attempt before it."""
    if not 1 <= c.ATTEMPT <= 3:
        raise SystemExit("the replication may be repeated twice at most (PREREGISTRATION.md): ATTEMPT is 1, 2 or 3")
    note = c.ROOT / "attempt"
    before = int(note.read_text()) if note.exists() else 1
    if c.ATTEMPT < before:
        raise SystemExit(f"attempt {before} has begun, there is no way back to {c.ATTEMPT}")
    if c.ATTEMPT > before:
        gate = c.ROOT / f"gate{'' if before == 1 else before}.json"
        if c.ATTEMPT != before + 1 or not gate.exists() or json.loads(gate.read_text())["passed"]:
            raise SystemExit(f"attempt {c.ATTEMPT} needs a failed attempt {c.ATTEMPT - 1} in {c.ROOT}")
        kept = c.ROOT / "done" / gate.stem
        if not kept.exists() or json.loads(kept.read_text())["files"].get(str(gate)) != [gate.stat().st_size, sample_of(gate, gate.stat().st_size)]:
            raise SystemExit(f"{gate} is not what its job left")
        if not explained(c.ATTEMPT, (HERE / "PREREGISTRATION.md").read_text(encoding="utf-8")):
            raise SystemExit(f"write the fault that was found into PREREGISTRATION.md first, on a line \"Attempt {c.ATTEMPT}: <the fault>, corrected in <commit>\". "
                             "The same questions, seed and code would only fail again")
        note.write_text(str(c.ATTEMPT))


def explained(number, text):
    """Does the registration name the fault behind this repeat, in some words, and a commit of this repository that corrects it?"""
    for line in re.findall(rf"^Attempt {number}:(.*)$", text, re.M):
        named = re.findall(r"\b[0-9a-f]{7,40}\b", line)
        if len(re.findall(r"[A-Za-z]{2,}", line)) >= 5 and any(
                not subprocess.run(["git", "cat-file", "-e", f"{x}^{{commit}}"], capture_output=True, cwd=HERE).returncode for x in named):
            return True
    return False


def show(*names):
    for name in names:
        path = c.ROOT / name
        if path.exists():
            print(f"\n== {path}\n{path.read_text(encoding='utf-8', errors='replace').rstrip()}")


def preflight():
    import importlib.util
    lost = [m for m in ("torch", "vllm", "transformers", "peft", "math_verify", "numpy", "pandas", "pyarrow", "psutil", "huggingface_hub")
            if importlib.util.find_spec(m) is None]
    if lost:
        raise SystemExit(f"missing Python packages: {', '.join(lost)} (pip install \"math-verify[antlr4_13_2]\" pandas pyarrow psutil; the rest: chains/setup.sh)")
    from stopping.code_tasks import self_test
    if os.environ.get("SANDBOX") == "user":
        raise SystemExit("SANDBOX=user leaves the network open to model-written programs: this study needs bubblewrap")
    trouble = self_test()
    if trouble:
        raise SystemExit(f"the sandbox for programs does not work here: {trouble}")
    from stopping.settle_judge import isolated
    trouble = isolated()
    if trouble:
        raise SystemExit(f"the sandbox for programs is not tight here: {trouble}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=STAGES + ("plan", "prepare", "all"))
    parser.add_argument("--cards", default="0", help="Card numbers, e.g. 0,1")
    parser.add_argument("--accept", metavar="WHY", help="Use results made by another version of the code; the reason is kept and printed")
    a = parser.parse_args()
    os.chdir(HERE)
    if a.stage == "plan":
        return show_plan()
    if a.stage == "all" and not c.SMOKE:
        raise SystemExit("\"all\" is for smoke runs only: the real stages have decisions between them")
    if not c.SMOKE and c.MODEL != "Qwen/Qwen3-4B":
        raise SystemExit(f"BASE_MODEL is {c.MODEL}: the registered study is about Qwen/Qwen3-4B")
    preflight()
    if not c.SMOKE and a.stage != "prepare":
        tested()
    c.ROOT.mkdir(parents=True, exist_ok=True)
    import fcntl
    lock = (c.ROOT / ".lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("this study is already running here")
    except OSError as error:            # some cluster file systems have no locks at all
        stamp(f"NOTE: {c.ROOT} cannot be locked ({error}): take care that this study is started only once")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("stopped"))
    attempt()
    changed = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip()
    stamp(f"stage {a.stage}{' (SMOKE: nothing here is a result)' if c.SMOKE else ''}, {c.MODEL}, cards {a.cards}, {cores()} cores, "
          f"code at {commit()}{' with uncommitted changes' if changed else ''}")
    if changed and not c.SMOKE:
        raise SystemExit(f"commit these changes first, or no one can say later what ran:\n{changed}")
    try:
        if a.stage == "prepare":
            runner = Runner(("check",), [], a.accept, only=ONLINE)
        else:
            runner = Runner(STAGES if a.stage == "all" else (a.stage,), a.cards.split(","), a.accept)
        if a.stage == "more" and not c.SMOKE:           # read only now: the runner has checked that these files are what their jobs left
            over = c.ROOT / "second_look.json"
            if over.exists() and json.loads(over.read_text()).get("final"):
                return show("second_look.md")
            if json.loads((c.ROOT / "first_look.json").read_text())["verdict"] != "UNDECIDED":
                raise SystemExit("the first look was not UNDECIDED: as registered, there is no second one")
        finished = runner.run()
    finally:
        stamp(f"card hours so far: {ledger()}")
    if finished:
        stamp(f"stage {a.stage} finished")
        if a.stage == "all":
            receipt("settle_smoke.json")
    if a.stage in ("check", "all"):
        show("where.txt", "form.json", f"logs/gate{c.TRY}.log")
    if a.stage in ("bank", "all"):
        show("labels.train.md", "logs/train.list.log", "logs/test.list.log", "logs/test.disjoint.log")
    if a.stage in ("study", "all"):
        show("labels.md", "first_look.md")
    if a.stage in ("more", "all"):
        show("second_look.md")


if __name__ == "__main__":
    main()
