"""Runs one LiveCodeBench program against its tests (vendored lcb_runner testing_util.run_test, 6 s per test).

Reads {"code", "input_output"} as JSON on stdin, prints {"results", "metadata"} on stdout. Started by grade.py in a
bubblewrap sandbox, one process per program, because run_test disables os functions in its own process
(reliability_guard) and model-written code must not reach the file system or the network.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "vendored"))
sys.set_int_max_str_digits(0)


def main():
    job = json.loads(sys.stdin.read())
    out = sys.stdout
    from lcb_testing_util import run_test
    try:
        results, metadata = run_test({"input_output": job["input_output"]}, test=job["code"], timeout=6)
    except BaseException as error:      # noqa: BLE001 - any crash of the program is a failed answer
        results, metadata = [-4], {"error": f"{type(error).__name__}: {error}"[:300]}
    out.write(json.dumps({"results": [r if isinstance(r, (bool, int)) else bool(r) for r in results],
                          "metadata": {k: str(v)[:300] for k, v in (metadata or {}).items()}}) + "\n")
    out.flush()


if __name__ == "__main__":
    main()
