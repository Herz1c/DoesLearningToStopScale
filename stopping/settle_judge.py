"""Runs programs against their tests and never takes a fault of the machine for a wrong answer.

    from stopping.settle_judge import judge
    judge([(key, program, tests), ...], first_failure=True)  ->  {key: {"passes": "110-", "status": "WRONG"}}

Status of a program:

    PASS       every test passed
    WRONG      a test failed or the program crashed on it
    TIMEOUT    out of time, and again in a second, quieter run (a time limit on a busy machine is not believed)
    BREAKS     no verdict twice, the second time alone in its own sandbox, while known-right programs passed there: the
               program breaks the judge (for one, by printing without end). Counted as failing; how many is reported

No batch can run for ever: a sandbox that takes longer than all its programs may take together is ended, and what it had not
judged has no verdict.

A program without a verdict while the known-right programs fail too is a fault of the machine: everything stops, nothing is
written. The same when more than 1% of a batch (and more than 5) end as BREAKS.
"""

import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

WORKER = str(Path(__file__).resolve().parents[1] / "evaluation" / "lcb_all_worker.py")
TEST_SECONDS = 7            # evaluation/lcb_worker.py: TIME_LIMIT, and a start
# What a sandboxed program must not be able to do. It only looks: no connection is tried.
PRISON = '''import os
seen = []
with open("/proc/net/dev") as stream:
    if any(":" in line and line.split(":")[0].strip() != "lo" for line in stream):
        seen.append("network")
for folder in ("/", "/usr", "/etc"):
    if os.access(folder, os.W_OK):
        seen.append("can write " + folder)
if any(name in os.environ for name in ("HF_TOKEN", "WANDB_API_KEY", "SSH_AUTH_SOCK", "AWS_SECRET_ACCESS_KEY")):
    seen.append("keys")
if os.path.exists(os.path.join(input(), ".ssh")):
    seen.append("home")
print(" ".join(seen) or "closed")
'''
KNOWN = ("print(sum(map(int, input().split())))\n", [{"input": "2 3\n", "output": "5\n"}] * 3)


class JudgeError(SystemExit):
    """The machine cannot judge programs now."""


def run_shares(shares, first_failure):
    """{key: marks} of everything that got a verdict line; each share in its own sandbox, side by side."""
    from concurrent.futures import ThreadPoolExecutor
    from stopping.code_tasks import sandbox_command

    def run(share):
        payload = "".join(json.dumps({"key": k, "code": p, "tests": t, "first_failure": first_failure}) + "\n" for k, p, t in share)
        limit = 120 + TEST_SECONDS * sum(len(t) for _, _, t in share)
        try:
            text = subprocess.run(sandbox_command(WORKER), input=payload.encode(), capture_output=True, timeout=limit).stdout
        except subprocess.TimeoutExpired as stopped:
            text = stopped.stdout or b""
        found = {}
        for line in text.decode("utf-8", "replace").splitlines():
            try:
                row = json.loads(line)
                found[row["key"]] = row["passes"]
            except (json.JSONDecodeError, KeyError, TypeError):
                continue            # half a line of a sandbox that died: those programs have no verdict
        return found
    merged = {}
    if shares:
        with ThreadPoolExecutor(len(shares)) as pool:
            for part in pool.map(run, shares):
                merged.update(part)
    return merged


def split(items, workers):
    return [s for s in (items[i::workers] for i in range(workers)) if s]


def works(workers, count=24):
    """How many of `count` known-right programs pass with that many workers."""
    items = [(str(k), *KNOWN) for k in range(count)]
    found = run_shares(split(items, workers), False)
    return sum(found.get(str(k)) == "111" for k in range(count))


def require(workers, count=24):
    passed = works(workers, count)
    if passed < count:
        raise JudgeError(f"the judge passes only {passed} of {count} known-right programs with {workers} workers: the machine is too busy or "
                         "the sandbox is broken (try JUDGE_WORKERS=2). Nothing was graded")


def isolated():
    """None when a program in the sandbox sees no network, no keys and no home folder, else what it can reach."""
    home = str(Path.home())
    found = run_shares([[("prison", PRISON, [{"input": home + "\n", "output": "closed\n"}])]], False)
    if found.get("prison") == "1":
        return None
    return "the check itself did not run" if "prison" not in found else "a program in it is not closed off from the network, the keys or the home folder"


def status_of(marks):
    return "PASS" if set(marks) == {"1"} else "TIMEOUT" if "0" not in marks and "T" in marks else "WRONG"


def judge(items, first_failure, workers=None, quiet=None):
    """items: [(key, program, tests)]. quiet: workers of the second run of programs that ran out of time."""
    from stopping.long_tasks import judge_workers
    if not items:
        return {}
    workers = workers or judge_workers()
    quiet = quiet or max(1, workers // 3)
    found = run_shares(split(items, workers), first_failure)
    silent = lambda key: key not in found or "J" in found[key]  # noqa: E731
    slow = [i for i in items if not silent(i[0]) and "T" in found[i[0]]]
    lost = [i for i in items if silent(i[0])]
    if slow:                                # whatever the number of workers was: the machine may have been busy with other things
        for item in slow:
            del found[item[0]]
        found.update(run_shares(split(slow, quiet), first_failure))
        lost += [i for i in slow if silent(i[0])]       # the first run's time limit is no verdict, nor is the second's silence
    breaks, timed = set(), {i[0] for i in slow}
    for item in lost:                       # one sandbox each, one at a time
        found.pop(item[0], None)
        found.update(run_shares([[item]], first_failure))
        if not silent(item[0]) and "T" in found[item[0]] and item[0] not in timed:      # its first time limit: once more, like all others
            del found[item[0]]
            found.update(run_shares([[item]], first_failure))
        if silent(item[0]):
            breaks.add(item[0])
    if breaks:
        require(1, 3)
        if len(breaks) > 5 and len(breaks) > 0.01 * len(items):
            raise JudgeError(f"{len(breaks)} of {len(items)} programs got no verdict twice: more than programs alone would explain. Nothing was graded")
    return {key: {"passes": "0" * len(tests), "status": "BREAKS"} if key in breaks
            else {"passes": found[key], "status": status_of(found[key])} for key, _, tests in items}
