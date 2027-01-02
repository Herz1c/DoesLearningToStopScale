"""Runs "short chains, long tests" (SHORT_CHAINS.md) on one or more cards.

    python chains/short.py plan
    python chains/short.py prepare                      # downloads and questions; no card, needs a network
    python stopping/short_test.py                       # on the GPU machine
    SMOKE=1 python chains/short.py all --cards 0        # everything in small; both are needed before a real stage starts
    python chains/short.py measure --cards 0            # how long the base thinks -> runs/short/measure.md
    python chains/short.py first --cards 0,1            # the seven arms -> runs/short/first.md
    python chains/short.py penalty --cards 0            # B and E with the presence penalty -> runs/short/penalty.md
    python chains/short.py limit --cards 0              # E against a fixed limit, both with the penalty -> runs/short/limit.md
    python chains/short.py again --cards 0,1            # E on new questions, with two more seeds -> runs/short/again.md
    python chains/short.py public --cards 0,1           # E on six public sets, those of ThinkingCap -> runs/short/public.md
    python chains/short.py wide --cards 0,1             # four kinds of questions, a second step of shortening -> runs/short/wide.md
    python chains/short.py meet --cards 0,1             # the better of its two arms, three seeds, on the public sets again -> runs/short/meet.md

The later stages read what the earlier ones left: run them in the same folder, with their runs/short and checkpoints/short. They need the tests and
the smoke run again whenever this file has changed; the finished jobs stay valid. "again" fetches one small file of questions (GSM8K) from Hugging Face,
"wide" two more (37 MB), "public" the public sets, from there and from GitHub (about 150 MB); it also needs: pip install emoji syllapy langdetect nltk immutabledict absl-py

Needs SOURCES (the question sources), SETTLE_RUN (runs/settle of the Settle study) and that study's data/, bench/ and bench_reference/.
Work in a clone of its own: never in the folder the Settle study runs from.

The scheduler is the Settle study's (chains/settle.py: Runner): jobs in the order of their needs, one try more after a failure, finished
work kept, results that were changed or made by another version of the code refused.
"""

import argparse
import collections
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from stopping import short_common as s  # noqa: E402
from stopping import settle_common as c, short_again, short_limit, short_penalty, short_public, short_wide  # noqa: E402
from chains import settle as runner  # noqa: E402

STAGES = ("measure", "first", "penalty", "limit", "again", "public", "wide", "meet")
ONLINE = ("prepare", "pools", "again.easy", "public.questions", "wide.sources")


def jobs():
    r, listed, names = s.ROOT, [], set()

    def add(stage, name, kind, needs, hours, script, *arguments):
        job = runner.Job(stage, name, kind, needs, hours, f"stopping/{script}.py", *arguments)
        assert name not in names and all(n in names for n in job.needs), name
        names.add(name)
        listed.append(job)

    def replies(stage, name, needs, hours, out, data, samples, cap, sampling, purpose, *more):
        add(stage, name, "card", needs, hours, "short_generate", "--data", r / "pool" / data, "--out", r / out, "--samples", samples, "--cap", cap,
            "--sampling", sampling, "--purpose", purpose, *more)
        add(stage, f"{name}.grades", "judge", name, 0.2, "short_grade", "--data", r / "pool" / data, "--replies", r / out)
    learn, p = ("--domains", "math", "choice"), s.PLAN
    add("measure", "prepare", "cpu", "", 0.1, "short_pools", "prepare")
    add("measure", "pools", "judge", "prepare", 0.5, "short_pools", "draw")
    add("measure", "check.train", "card", "prepare", 0.3, "short_train", "--check", "--out", s.CKPT / "check")
    add("measure", "check.replies", "card", "check.train", 0.1, "short_check", "replies", s.CKPT / "check" / "merged")
    add("measure", "check.compare", "card", "check.replies", 0.05, "short_check", "compare", s.CKPT / "check" / "merged")
    add("measure", "check.gradient", "card", "check.replies", 0.1, "short_check", "gradient", s.CKPT / "check")
    replies("measure", "plain", "pools check.compare check.gradient", 2.0, "measure/plain.jsonl", "dev.jsonl", p["measure_samples"], "test", "plain", "measure")
    replies("measure", "penalty", "pools check.compare check.gradient", 1.0, "measure/penalty.jsonl", "dev.jsonl", p["penalty_samples"], "test", "penalty", "measure")
    add("measure", "measured", "cpu", "plain.grades penalty.grades", 0.01, "short_report", "measure")
    replies("first", "own", "measured", 2.0, "bank/own.jsonl", "train.jsonl", p["own"], "train", "chosen", "bank")
    replies("first", "concise", "measured", 0.7, "bank/concise.jsonl", "train.jsonl", p["concise"], "train", "chosen", "bank.concise", "--concise")
    add("first", "bank", "cpu", "own.grades concise.grades", 0.01, "short_bank")
    replies("first", "base", "measured", 2.0, "first/base.jsonl", "dev.jsonl", p["base_samples"], "test", "chosen", "first", *learn)
    replies("first", "brief", "measured", 0.8, "first/brief.jsonl", "dev.jsonl", p["samples"], "test", "chosen", "first", *learn, "--concise")
    add("first", "cap", "card", "base", 0.5, "short_cap")
    add("first", "settle.pick", "cpu", "bank", 0.01, "short_settle", "pick")
    add("first", "settle.read", "card", "settle.pick", 0.8, "short_settle", "read")
    add("first", "settle.label", "cpu", "settle.read", 0.1, "short_settle", "label")
    for arm in s.ARMS:
        if arm == "F":
            add("first", "train.F", "card", "settle.label", 1.5, "short_settle", "train", "--out", s.CKPT / arm)
        else:
            add("first", f"train.{arm}", "card", "bank", 0.5 if arm in "ABE" else 1.2, "short_train", "--arm", arm, "--out", s.CKPT / arm, "--seed", 0)
        replies("first", arm, f"train.{arm}", 0.7, f"first/{arm}.jsonl", "dev.jsonl", p["samples"], "test", "chosen", "first", *learn, "--model", s.CKPT / arm / "merged",
                *(("--once",) if arm == "F" else ()))
    add("first", "compared", "cpu", "base.grades brief.grades cap " + " ".join(f"{a}.grades" for a in s.ARMS), 0.01, "short_report", "first")
    replies("penalty", "penalty.base", "compared", 2.7, "penalty/base.jsonl", "dev.jsonl", p["base_samples"], "test", "penalty", "with_penalty", *learn)
    for arm in short_penalty.ARMS:
        replies("penalty", f"penalty.{arm}", "compared", 1.1, f"penalty/{arm}.jsonl", "dev.jsonl", p["samples"], "test", "penalty", "with_penalty", *learn, "--model", s.CKPT / arm / "merged")
    add("penalty", "penalty.compared", "cpu", "penalty.base.grades " + " ".join(f"penalty.{a}.grades" for a in short_penalty.ARMS), 0.01, "short_penalty")

    def limited(stage, name, needs, hours, data, out, start, samples, *more):
        add(stage, name, "card", needs, hours, "short_limit", "answers", "--data", r / "pool" / data, "--replies", r / out, "--first", start, "--samples", samples, *more)
    limited("limit", "limit.base", "penalty.compared", 1.0, "dev.jsonl", "penalty/base.jsonl", 0, p["base_samples"])
    limited("limit", "limit.E", "penalty.compared", 0.4, "dev.jsonl", "penalty/E.jsonl", 0, p["samples"], "--model", s.CKPT / "E" / "merged")
    add("limit", "limit.compared", "cpu", "limit.base limit.E", 0.01, "short_limit", "report")
    again = short_again
    add("again", "again.easy", "cpu", "prepare", 0.05, "short_again", "easy")
    add("again", "again.pool", "judge", "pools again.easy", 0.7, "short_again", "draw")
    replies("again", "again.base", "again.pool limit.compared", 5.3, "again/base.jsonl", "again.jsonl", again.BAND + again.JUDGED, "test", "penalty", "again")
    for k in again.SEEDS:
        if k:
            add("again", f"again.train{k}", "card", "bank limit.compared", 0.6, "short_train", "--arm", "E", "--out", again.merged(k).parent, "--seed", k)
        replies("again", f"again.E{k}", f"again.pool limit.compared {f'again.train{k}' if k else 'train.E'}", 1.3, f"again/E{k}.jsonl", "again.jsonl", again.SAMPLES, "test", "penalty", f"again.E{k}",
                "--model", again.merged(k))
    limited("again", "again.limit", "again.base", 0.9, "again.jsonl", "again/base.jsonl", again.BAND, again.JUDGED)
    add("again", "again.compared", "cpu", "again.base.grades again.limit " + " ".join(f"again.E{k}.grades" for k in again.SEEDS), 0.01, "short_again", "report")
    add("public", "public.questions", "cpu", "pools again.compared", 0.1, "short_public", "questions")
    hours = {"few": (1.2, 0.5), "more": (1.6, 0.6), "many": (0.6, 0.25)}
    for model in short_public.MODELS:
        for name, (_, of_base, of_seed) in short_public.LISTS.items():
            base, job, data, out = model == "base", f"public.{name}.{model}", short_public.pool(name), short_public.FOLDER / f"{name}.{model}.jsonl"
            add("public", job, "card", "public.questions", hours[name][0 if base else 1], "short_generate", "--data", data, "--out", out, "--samples", of_base if base else of_seed,
                "--cap", "test", "--sampling", "penalty", "--purpose", f"public.{model}", *(() if base else ("--model", again.merged(int(model[1:])))))
            add("public", f"{job}.grades", "judge", job, 0.2, "short_public", "grade", "--data", data, "--replies", out)
    add("public", "public.compared", "cpu", " ".join(f"public.{n}.{m}.grades" for m in short_public.MODELS for n in short_public.LISTS), 0.01, "short_public", "report")
    wide = short_wide

    def written(stage, name, needs, hours, data, out, samples, purpose, *more):
        add(stage, name, "card", needs, hours, "short_wide", "replies", "--data", data, "--out", out, "--samples", samples, "--cap", "test", "--sampling", "penalty", "--purpose", purpose, *more)
    train, test, second = (wide.POOL / f"wide.{n}.jsonl" for n in ("train", "test", "second"))

    def graded(name, data, out):
        add("wide", f"{name}.grades", "judge", name, 0.2, "short_wide", "grade", "--data", data, "--replies", out)
    add("wide", "wide.sources", "cpu", "public.compared", 0.05, "short_wide", "sources")
    add("wide", "wide.questions", "judge", "pools again.pool public.questions wide.sources", 1.0, "short_wide", "draw")
    add("wide", "wide.check", "card", "wide.questions", 0.1, "short_wide", "check")
    for name, needs, hours, data, samples, more in (("plain", "wide.check", 0.9, train, 1, ()), ("brief1", "wide.check", 4.3, train, wide.BRIEF, ("--short", "--concise")),
                                                    ("brief2", "wide.train.W", 2.1, second, wide.BRIEF, ("--short", "--concise", "--model", wide.ARMS["W"]))):
        written("wide", f"wide.{name}", needs, hours, data, wide.FOLDER / f"{name}.jsonl", samples, f"wide.{name}", *more)
        graded(f"wide.{name}", data, wide.FOLDER / f"{name}.jsonl")
        if name != "plain":
            k = int(name[-1])
            add("wide", f"wide.bank{k}", "cpu", f"wide.plain.grades wide.{name}.grades", 0.01, "short_wide", "bank", "--round", k)
            add("wide", f"wide.train.{'W' if k == 1 else 'W2'}", "card", f"wide.bank{k}", 0.8, "short_wide", "train", "--round", k, "--seed", 0, "--out", wide.ARMS["W" if k == 1 else "W2"].parent)
    for name, needs, hours in (("base", "wide.check", 2.4), ("E", "wide.check", 1.3), ("W", "wide.train.W", 1.1), ("W2", "wide.train.W2", 0.9)):
        out = wide.FOLDER / f"test.{name}.jsonl"
        written("wide", f"wide.test.{name}", needs, hours, test, out, wide.BAND + wide.JUDGED if name == "base" else wide.SAMPLES, "wide.test", *(() if name == "base" else ("--model", wide.ARMS[name])))
        graded(f"wide.test.{name}", test, out)
    add("wide", "wide.compared", "cpu", " ".join(f"wide.test.{n}.grades" for n in ("base", *wide.ARMS)), 0.01, "short_wide", "report")
    for k in again.SEEDS:
        if k:
            add("meet", f"meet.train{k}", "card", "wide.compared", 0.8, "short_wide", "train", "--seed", k, "--out", s.CKPT / f"chosen_s{k}")
        for name, (_, _, of_seed) in short_public.LISTS.items():
            job, out = f"meet.{name}.{k}", wide.MEET / f"{name}.{k}.jsonl"
            written("meet", job, f"wide.compared{f' meet.train{k}' if k else ''}", {"few": 0.9, "more": 2.0, "many": 0.15}[name], short_public.pool(name), out, of_seed, f"meet.{k}", "--chosen", k)
            add("meet", f"{job}.grades", "judge", job, 0.2, "short_public", "grade", "--data", short_public.pool(name), "--replies", out)
    add("meet", "meet.compared", "cpu", " ".join(f"meet.{n}.{k}.grades" for k in again.SEEDS for n in short_public.LISTS), 0.01, "short_wide", "meet")
    return listed


def results(job):
    script, at = Path(job.command[0]).stem, {a: b for a, b in zip(job.command, job.command[1:]) if a.startswith("--")}
    out, r = Path(at["--out"]) if "--out" in at else None, s.ROOT
    if script == "short_generate":
        return [out]
    if script == "short_grade":
        return [Path(at["--replies"][:-len(".jsonl")] + ".grades.jsonl")]
    if script == "short_limit":
        return [short_limit.limit_path(at["--replies"])] if job.command[1] == "answers" else [r / "limit.json", r / "limit.md"]
    if script == "short_again":
        return {"easy": [r / "again" / "gsm8k.jsonl"], "draw": [r / "pool" / "again.jsonl", r / "pool" / "again.against.jsonl"], "report": [r / "again.json", r / "again.md"]}[job.command[1]]
    if script == "short_public":
        return {"questions": [short_public.pool(n) for n in short_public.LISTS] + [short_public.BENCH / "lcb_tests.jsonl"], "report": [r / "public.json", r / "public.md"],
                "grade": [Path(at["--replies"][:-len(".jsonl")] + ".grades.jsonl")] if "--replies" in at else []}[job.command[1]]
    if script == "short_wide":
        wide, k = short_wide, at.get("--round")
        return {"sources": [wide.FOLDER / f"{n}.jsonl" for n in wide.SOURCES], "draw": [wide.POOL / f"wide.{n}.jsonl" for n in ("train", "test", "against")], "check": [wide.FOLDER / "check.json"], "replies": [out],
                "grade": [Path(at["--replies"][:-len(".jsonl")] + ".grades.jsonl")] if "--replies" in at else [], "train": sorted((out / "merged").glob("*")) + [out / "done.json"] if out else [],
                "bank": [wide.FOLDER / f"examples{k}.jsonl", r / f"wide.bank{k}.json", r / f"wide.bank{k}.md"] + ([wide.POOL / "wide.second.jsonl"] if k == "1" else []),
                "report": [r / "wide.json", r / "wide.md"], "meet": [r / "meet.json", r / "meet.md"]}[job.command[1]]
    if script == "short_settle" and job.command[1] != "train":
        return {"pick": [r / "bank" / "settle" / "questions.jsonl", r / "form.json"], "read": [r / "bank" / "settle" / "reads.jsonl"], "label": [r / "bank" / "settle" / "labels.jsonl"]}[job.command[1]]
    if script in ("short_train", "short_settle"):
        return sorted((out / "merged").glob("*")) + [out / "done.json"]
    return {"short_pools": [r / "math500.jsonl", r / "avoid_aime.jsonl"] if job.command[1:] == ["prepare"] else [r / "pool" / f"{n}.jsonl" for n in ("against", "dev", "train")],
            "short_check": [r / "check.json"] if "compare" in job.command else [r / "check.gradient.json"] if "gradient" in job.command else [r / "check" / f"{n}.jsonl" for n in ("base", "merged")],
            "short_bank": [r / "bank" / "examples.jsonl", r / "bank.json"], "short_cap": [r / "first" / "cap.jsonl"],
            "short_penalty": [r / "penalty.json", r / "penalty.md"],
            "short_report": [s.SETTINGS, r / "dev.tags.json", r / "measure.md"] if job.command[-1] == "measure" else [r / "first.json", r / "first.md"]}[script]


def libraries(others=runner.libraries):
    """Also the kernels Transformers takes for the linear attention when they are there: with others the training is another."""
    from importlib import metadata
    found = others()
    for name in ("flash-linear-attention", "causal-conv1d", "kernels"):
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = None
    return found


def report(job):
    """No job's code may change unnoticed here: the first report also writes the settings that later jobs use."""
    return False


def code_print(reports=True):
    texts = {name: text for script in {j.command[0] for j in jobs()} | {"stopping/short_test.py"} for name, text in runner.files_of(script)}
    for name in ("chains/short.py", "chains/settle.py"):
        texts[name] = c.program(HERE / name)
    if not reports:
        del texts["stopping/short_test.py"]
    return c.fingerprint(sorted(texts.items()), runner.libraries())


for name, value in {"jobs": jobs, "libraries": libraries, "STAGES": STAGES, "ONLINE": ONLINE, "results": results, "report": report, "code_print": code_print,
                    "SILENT": {"card": 2 * 60 * 60},            # near the end only replies of 100,000 tokens are left, and none may end for long
                    "RECEIPTS": {"short_tests.json": ("python stopping/short_test.py", True), "short_smoke.json": ("SMOKE=1 python chains/short.py all --cards 0", False)}}.items():
    setattr(runner, name, value)
runner.Runner.DRILL = {"base": lambda: len(c.read_rows(s.ROOT / "first" / "base.jsonl")) >= 3, "train.F": lambda: (s.CKPT / "F" / "state.pt").exists()}


def right_arms():
    """The stage "penalty" is for the arms that went on, and for no others."""
    path = s.ROOT / "first.json"
    if not path.exists():
        raise SystemExit(f"{path} is missing: the stage \"first\" writes it")
    went = json.loads(path.read_text())["goes_on"]
    if sorted(went) != sorted(short_penalty.ARMS):
        raise SystemExit(f"{path} lets {', '.join(went) or 'no arm'} go on, stopping/short_penalty.py is written for {', '.join(short_penalty.ARMS)}")


def allowed():
    """Registered: with E clearly behind a fixed limit there is no point in repeating it."""
    path = s.ROOT / "limit.json"
    if not path.exists():
        raise SystemExit(f"{path} is missing: the stage \"limit\" writes it")
    if json.loads(path.read_text())["verdict"] == "worse":
        raise SystemExit(f"{path}: E is clearly worse than a fixed limit on long questions. As written down, it is not repeated")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=STAGES + ("plan", "prepare", "all"))
    parser.add_argument("--cards", default="0")
    a = parser.parse_args()
    os.chdir(HERE)
    if a.stage == "plan":
        for stage in STAGES:
            mine, count = [j for j in jobs() if j.stage == stage], collections.Counter(j.kind for j in jobs() if j.stage == stage)
            print(f"{stage}: {dict(count)}; " + "; ".join(f"{n} card{'s' if n > 1 else ''}: {wall:.1f} h, {used:.1f} card hours" for n in (1, 2, 4) for wall, used in [runner.simulate(mine, n)]))
        return print("Estimates; the stage \"measure\" gives the real speed.")
    if a.stage == "all" and not c.SMOKE:
        raise SystemExit("\"all\" is for smoke runs only: look at measure.md before the arms are trained")
    if not c.SMOKE and c.MODEL != "Qwen/Qwen3.5-4B":
        raise SystemExit(f"SHORT_MODEL is {c.MODEL}: this study is about Qwen/Qwen3.5-4B")
    if (HERE / "runs" / "settle" / "ledger.tsv").exists():
        raise SystemExit("the Settle study runs from this folder: use a clone of its own for this one")
    runner.preflight()
    if not c.SMOKE and a.stage != "prepare":
        runner.tested()
    if a.stage == "penalty" and not c.SMOKE:
        right_arms()
    if a.stage == "again" and not c.SMOKE:
        allowed()
    if a.stage == "meet" and not c.SMOKE:
        if not (s.ROOT / "wide.json").exists():
            raise SystemExit(f"{s.ROOT / 'wide.json'} is missing: the stage \"wide\" writes it")
        short_wide.chosen(0)            # stops here when no arm may go on
    s.ROOT.mkdir(parents=True, exist_ok=True)
    import fcntl
    lock = (s.ROOT / ".lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("this study is already running here")
    except OSError as error:
        runner.stamp(f"NOTE: {s.ROOT} cannot be locked ({error}): take care that this is started only once")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("stopped"))
    changed = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip()
    runner.stamp(f"stage {a.stage}{' (SMOKE: nothing here is a result)' if c.SMOKE else ''}, {c.MODEL}, cards {a.cards}, {runner.cores()} cores, code at {runner.commit()}")
    if changed and not c.SMOKE:
        raise SystemExit(f"commit these changes first, or no one can say later what ran:\n{changed}")
    try:
        if a.stage == "prepare":
            finished = runner.Runner(("measure",), [], only=ONLINE).run()
        else:
            finished = runner.Runner(STAGES if a.stage == "all" else (a.stage,), a.cards.split(",")).run()
    finally:
        runner.stamp(f"card hours so far: {runner.ledger()}")
    if finished:
        runner.stamp(f"stage {a.stage} finished")
        if a.stage == "all":
            runner.receipt("short_smoke.json")
    if a.stage != "prepare":
        runner.show(*{"measure": ("measure.md",), "penalty": ("penalty.md",), "limit": ("limit.md",), "again": ("again.md",), "public": ("public.md",), "wide": ("wide.bank1.md", "wide.bank2.md", "wide.md"), "meet": ("meet.md",),
                        "all": ("bank.md", "first.md", "penalty.md", "limit.md", "again.md", "public.md", "wide.bank1.md", "wide.bank2.md", "wide.md", "meet.md")}.get(a.stage, ("bank.md", "first.md")))


if __name__ == "__main__":
    main()
