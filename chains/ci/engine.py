"""The real vLLM behind settle_common.Stream and settle_generate.py, on a processor with a tiny random model: do the calls still fit this version?

    BASE_MODEL=FOLDER SMOKE=1 python chains/ci/engine.py
"""

import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evaluation import chat  # noqa: E402
from stopping import settle_common as c  # noqa: E402


def main():
    if sys.argv[1:] == ["generate"]:
        out = c.ROOT / "ci" / "replies.jsonl"
        c.write_rows(c.ROOT / "ci" / "data.jsonl", [{"id": f"q{k}", "prompt": [{"role": "user", "content": f"What is {k} plus 2?"}], "answer": "2", "task": "math_boxed"} for k in range(6)])
        (c.ROOT / "form.json").write_text(json.dumps({"form": "newline"}))
        for _ in range(2):          # the second time there is nothing left to do
            subprocess.run([sys.executable, "stopping/settle_generate.py", "--data", str(c.ROOT / "ci/data.jsonl"), "--out", str(out), "--sampling", "math500", "--cap", "60", "--samples", "2",
                            "--force-capped"], check=True)
        rows, forced = c.keyed(c.read_rows(out)), c.keyed(c.read_rows(c.ROOT / "ci" / "replies.forced.jsonl"))
        assert len(rows) == 12 and set(forced) == {k for k, r in rows.items() if not r["finished"]} and all(0 < r["tokens"] <= 60 for r in rows.values())
        return print("GENERATE OK")
    engine, seen = c.Stream(600, 8), {}
    prefix = list(range(1000, 1400))
    jobs = [((k, "greedy"), prefix[:200 + 10 * k], dict(c.SAMPLING["greedy"], max_tokens=16)) for k in range(20)]
    jobs += [((k, "stop"), prefix[:50], dict(c.SAMPLING["greedy"], max_tokens=40, stop=["```"])) for k in range(2)]
    jobs += [((k, name), prefix[:100], dict(c.SAMPLING["test" if name[0] == "t" else "train"], max_tokens=30, seed=7 + k)) for k in range(10) for name in ("test1", "test2", "rollout")]
    engine.run(jobs, lambda key, output: seen.__setitem__(key, output), "engine", len(jobs))
    assert set(seen) == {j[0] for j in jobs}, "a reply is missing or has another name"
    assert all(o.finish_reason in ("stop", "length") and 0 < len(o.token_ids) <= 40 and isinstance(o.text, str) for o in seen.values())
    assert list(seen[0, "stop"].token_ids) == list(seen[1, "stop"].token_ids)
    assert all(list(seen[k, "test1"].token_ids) == list(seen[k, "test2"].token_ids) for k in range(10)), "the same seed gave another reply"
    assert len({tuple(seen[k, "test1"].token_ids) for k in range(10)}) > 1
    print("ENGINE OK", flush=True)
    return True


if __name__ == "__main__":
    if main():
        chat.leave()
