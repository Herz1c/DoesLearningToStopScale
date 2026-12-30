"""evaluation/lcb_worker.py for a different question: not whether a program passes, but which tests it passes.

Reads {"key", "code", "tests", "first_failure"} per line on stdin; writes {"key", "passes"} with one character per test:

    1 passed    0 wrong or crashed    T out of time    J the judge itself broke    - not run

After three tests out of time the rest are T without being run. With "first_failure" the run ends at the first test that is
not passed (grading needs no more). J ends it too: whether the program or the machine is to blame is decided by the caller
(stopping/settle_judge.py), never here. Standard-input tests only. Executes untrusted code: the caller provides the sandbox.
"""

import json
import os
import sys
import tempfile

from lcb_worker import PRELUDE, run, same_output

GIVE_UP = 3


def passes(item, directory):
    marks = ""
    try:
        path = os.path.join(directory, "solution.py")
        with open(path, "w", encoding="utf-8", errors="replace") as stream:
            stream.write(PRELUDE + item["code"])
        for test in item["tests"]:
            if marks.count("T") >= GIVE_UP:
                marks += "T"
                continue
            out, error = run(path, test["input"])
            marks += "T" if error == "time limit" else "0" if error else "1" if same_output(out, test["output"]) else "0"
            if item.get("first_failure") and marks[-1] != "1":
                break
    except Exception:     # noqa: BLE001 -- not a verdict on the program
        marks += "J"
    return marks.ljust(len(item["tests"]), "-")


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        item = json.loads(line)
        with tempfile.TemporaryDirectory() as directory:
            marks = passes(item, directory)
        print(json.dumps({"key": item["key"], "passes": marks}), flush=True)


if __name__ == "__main__":
    main()
