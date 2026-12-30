"""evaluation/lcb_worker.py for a different question: not whether a program passes, but which tests it passes.

Reads the same lines on stdin; writes {"key", "passes"} with one character per test: 1 passed, 0 wrong or crashed,
T out of time. After three tests out of time the rest are T without being run. Standard-input tests only.
Executes untrusted code: the caller provides the sandbox (stopping/code_tasks.py).
"""

import json
import os
import sys
import tempfile

from lcb_worker import PRELUDE, run, same_output

GIVE_UP = 3


def passes(item, directory):
    path = os.path.join(directory, "solution.py")
    with open(path, "w", encoding="utf-8") as stream:
        stream.write(PRELUDE + item["code"])
    marks = ""
    for test in item["tests"]:
        if marks.count("T") >= GIVE_UP:
            marks += "T"
            continue
        out, error = run(path, test["input"])
        marks += "T" if error == "time limit" else "0" if error else "1" if same_output(out, test["output"]) else "0"
    return marks


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        item = json.loads(line)
        with tempfile.TemporaryDirectory() as directory:
            try:
                marks = passes(item, directory)
            except Exception:     # noqa: BLE001 -- a program that breaks the judge passes nothing
                marks = "0" * len(item["tests"])
        print(json.dumps({"key": item["key"], "passes": marks}), flush=True)


if __name__ == "__main__":
    main()
