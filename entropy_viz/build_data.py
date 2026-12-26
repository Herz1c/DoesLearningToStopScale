"""Questions for the entropy diagnostic: three difficulty tiers, 20 each, in the long-track prompt format.

    python entropy_viz/build_data.py --out data/entropy_4b.jsonl

- gsm8k      GSM8K test, 20 drawn at random                                  (math_boxed)
- math500    MATH-500, 4 per level 1-5                                       (math_boxed)
- gpqa       GPQA-Diamond, 20 drawn at random, options shuffled once per question  (multiple_choice)

Prompts use the suffixes of stopping/long_tasks.py, the format the long-reasoning pilot adapter was trained
on, so stopping/grading.py grades every row as it grades the long track.
"""

import argparse
import csv
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stopping.long_tasks import CHOICE_SUFFIX, MATH_SUFFIX  # noqa: E402

REVISIONS = {"openai/gsm8k": "740312add88f781978c0658806c59bc2815b9866",
             "HuggingFaceH4/MATH-500": "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
             "Idavidrein/gpqa": "83022cefff930aea54f654c0b282e74b9eeda5c6"}


def hub(repo, name):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo, name, repo_type="dataset", revision=REVISIONS[repo])


def user(text):
    return [{"role": "user", "content": text}]


def gsm8k(rng, count):
    import pandas as pd
    rows = pd.read_parquet(hub("openai/gsm8k", "main/test-00000-of-00001.parquet")).to_dict("records")
    out = []
    for k in sorted(rng.sample(range(len(rows)), count)):
        r = rows[k]
        out.append({"prompt": user(r["question"].strip() + MATH_SUFFIX),
                    "answer": r["answer"].split("####")[-1].strip().replace(",", ""),
                    "task": "math_boxed", "source": "gsm8k", "part": "gsm8k", "name": f"gsm8k-test-{k}"})
    return out


def math500(rng, per_level):
    rows = [json.loads(line) for line in open(hub("HuggingFaceH4/MATH-500", "test.jsonl"), encoding="utf-8")]
    out = []
    for level in range(1, 6):
        pool = [r for r in rows if int(r["level"]) == level]
        for r in rng.sample(pool, per_level):
            out.append({"prompt": user(r["problem"].strip() + MATH_SUFFIX), "answer": r["answer"],
                        "task": "math_boxed", "source": "math500", "part": f"level{level}",
                        "name": r["unique_id"]})
    return out


def gpqa(rng, count):
    with open(hub("Idavidrein/gpqa", "gpqa_diamond.csv"), encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    out = []
    for r in rng.sample(rows, count):
        options = [r["Correct Answer"], r["Incorrect Answer 1"], r["Incorrect Answer 2"], r["Incorrect Answer 3"]]
        order = list(range(4))
        random.Random(f"gpqa:{r['Record ID']}").shuffle(order)       # the same order as evaluation/reference.py
        text = "\n".join(f"{'ABCD'[i]}. {options[j].strip()}" for i, j in enumerate(order))
        out.append({"prompt": user(f"{r['Question'].strip()}\n\n{text}{CHOICE_SUFFIX}"),
                    "answer": "ABCD"[order.index(0)], "task": "multiple_choice", "source": "gpqa",
                    "part": r.get("High-level domain", "gpqa"), "name": r["Record ID"]})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=20, help="Questions per set")
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--extra-gpqa", type=int, default=0,
                        help="Append this many further GPQA-Diamond questions to an existing --out (earlier lines, and "
                             "so the question ids of finished rollouts, stay as they are)")
    arguments = parser.parse_args()
    rng = random.Random(arguments.seed)
    if arguments.extra_gpqa:
        rows = [json.loads(line) for line in arguments.out.read_text(encoding="utf-8").splitlines() if line.strip()]
        used = {r["name"] for r in rows if r["source"] == "gpqa"}
        fresh = [r for r in gpqa(random.Random(arguments.seed + 1), 198) if r["name"] not in used][:arguments.extra_gpqa]
        arguments.out.write_text("".join(json.dumps(r) + "\n" for r in rows + fresh), encoding="utf-8")
        return print(f"{arguments.out}: {len(rows)} + {len(fresh)} GPQA = {len(rows) + len(fresh)} questions")
    rows = gsm8k(rng, arguments.count) + math500(rng, arguments.count // 5) + gpqa(rng, arguments.count)
    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    arguments.out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print(f"{arguments.out}: {len(rows)} questions", {s: sum(r["source"] == s for r in rows) for s in ("gsm8k", "math500", "gpqa")})


if __name__ == "__main__":
    main()
