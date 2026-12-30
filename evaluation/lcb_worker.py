"""Runs model-written programs against LiveCodeBench tests, one stream per process.

Reads one JSON object per line on stdin, {"key", "code", "tests": [{"input", "output", "testtype"}], "func_name"},
and writes one verdict per line: {"key", "passed": bool, "error": str or null}.

Two kinds of test, as in the benchmark: "stdin" (the program reads the input and prints the answer; outputs are
compared line by line, numbers with a small tolerance) and "functional" (the method `func_name` of the class
`Solution` is called with the JSON-decoded arguments, one per input line, and its result compared with the
JSON-decoded output). Every test runs in its own Python process with a time limit; the first failing test ends
the program's run. Executes untrusted code: the caller provides the sandbox (stopping/code_tasks.py).
"""

import json
import math
import os
import re
import subprocess
import sys
import tempfile

TIME_LIMIT = 6          # seconds per test, the benchmark's default
OUTPUT_BYTES = 16 * 1024 ** 2       # more than any right answer; a program printing without end fails instead of filling the memory
WHOLE = re.compile(r"([+-]?\d{1,4000})(?:\.0*)?")      # 5, 5. and 5.00
PRELUDE = ("import sys, os, re, math, heapq, bisect, itertools, functools, collections, string, random, operator\n"
           "from typing import *\nfrom collections import *\nfrom itertools import *\nfrom functools import *\n"
           "from heapq import *\nfrom bisect import *\nfrom math import *\nfrom builtins import *\nsys.setrecursionlimit(1000000)\n")
CALLER = """
import json as _json, sys as _sys
_args = [_json.loads(line) for line in _sys.stdin.read().split("\\n") if line.strip()]
_result = Solution().{name}(*_args)
if isinstance(_result, tuple):
    _result = list(_result)
print("\\n__RESULT__" + _json.dumps(_result))
"""


def same_token(got, expected):
    """Equal as text, or as numbers: whole numbers exactly, also when written 5.0 and however large (as text: a float has only
    16 digits), others - and those written like 1e20 - within 1e-6. "nan" and "inf" are no
    numbers here (nan compares false with everything, so it used to pass as equal to anything; corrected 2026-12-30)."""
    if got == expected:
        return True
    whole = WHOLE.fullmatch(got), WHOLE.fullmatch(expected)
    if all(whole):
        return int(whole[0][1]) == int(whole[1][1])
    try:
        a, b = float(got), float(expected)
    except ValueError:
        return False
    if not (math.isfinite(a) and math.isfinite(b)):
        return False
    if a.is_integer() and b.is_integer() and max(abs(a), abs(b)) < 2 ** 53:     # beyond that every float is a whole number
        return a == b
    return abs(a - b) <= 1e-6 * max(1.0, abs(b))


def same_output(got, expected):
    got_lines = [line.strip() for line in got.strip().splitlines()]
    expected_lines = [line.strip() for line in expected.strip().splitlines()]
    if got_lines == expected_lines:
        return True
    if len(got_lines) != len(expected_lines):
        return False
    for a, b in zip(got_lines, expected_lines):
        if a == b:
            continue
        ta, tb = a.split(), b.split()
        if len(ta) != len(tb):
            return False
        if not all(map(same_token, ta, tb)):
            return False
    return True


def limit_output():
    import resource
    resource.setrlimit(resource.RLIMIT_FSIZE, (OUTPUT_BYTES, OUTPUT_BYTES))


def run(path, text):
    """(output, error). Output goes to files, whose size the system limits, not to pipes held in this process's memory."""
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        try:
            done = subprocess.run([sys.executable, path], input=text.encode("utf-8", "replace"), stdout=out, stderr=err, timeout=TIME_LIMIT,
                                  preexec_fn=limit_output if os.name == "posix" else None)
        except subprocess.TimeoutExpired:
            return None, "time limit"
        out.seek(0)
        err.seek(0)
        if done.returncode != 0:
            last = err.read(1_000_000).decode("utf-8", "replace").strip().splitlines()[-1:]
            return None, f"runtime error: {last[0][:160]}" if last else "runtime error"
        return out.read().decode("utf-8", "replace").replace("\r\n", "\n"), None


def judge(item, directory):
    functional = bool(item["tests"]) and item["tests"][0].get("testtype") == "functional"
    source = PRELUDE + item["code"] + (CALLER.format(name=item["func_name"]) if functional else "")
    path = os.path.join(directory, "solution.py")
    with open(path, "w", encoding="utf-8") as stream:
        stream.write(source)
    for index, test in enumerate(item["tests"]):
        out, error = run(path, test["input"])
        if error:
            return False, f"test {index}: {error}"
        if functional:
            marker = out.rfind("__RESULT__")
            try:
                if marker < 0 or json.loads(out[marker + len("__RESULT__"):]) != json.loads(test["output"]):
                    return False, f"test {index}: wrong answer"
            except json.JSONDecodeError:
                return False, f"test {index}: wrong answer"
        elif not same_output(out, test["output"]):
            return False, f"test {index}: wrong answer"
    return True, None


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        item = json.loads(line)
        with tempfile.TemporaryDirectory() as directory:
            try:
                passed, error = judge(item, directory)
            except Exception as failure:     # noqa: BLE001 -- any failure of the judge is a verdict
                passed, error = False, f"judge: {type(failure).__name__}: {str(failure)[:160]}"
        print(json.dumps({"key": item["key"], "passed": passed, "error": error}), flush=True)


if __name__ == "__main__":
    main()
