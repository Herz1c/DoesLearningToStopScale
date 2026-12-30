"""Arm F: Settle's objective (arXiv 2609.38997) on Qwen3.5-4B. Labels and training loop are the Settle study's, unchanged.

    python stopping/short_settle.py pick                                # <root>/bank/settle/questions.jsonl (processor)
    python stopping/short_settle.py read                                # an answer forced at up to 40 places of every chain (GPU)
    python stopping/short_settle.py label                               # stop where this and all later answers are the last one (processor)
    python stopping/short_settle.py train --out checkpoints/short/F     # GPU

1,000 chains: all 8 ordinary replies of 125 questions, those right in 25-75% of them first (the paper: 50 questions of "intermediate difficulty",
20 replies). Chains cut by the training length belong in, as in the paper. Its settings are kept: stop weight 0.10, KL weight 0.20, r 32, alpha 64, 3e-4, 375 updates.

What is ours: this family has ordinary attention in 8 of 32 layers only. In the others the adapter sits on the projections of the linear attention.
And after the first </think> of a reply a second one is not allowed (short_generate.py --once).
"""

import argparse
import json
from pathlib import Path
import random
from types import SimpleNamespace
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stopping import short_common as s  # noqa: E402
from evaluation import chat  # noqa: E402
from stopping import settle_common as c, settle_labels, short_bank  # noqa: E402

FOLDER, OWN = s.ROOT / "bank" / "settle", s.ROOT / "bank" / "own.jsonl"


def order(right, samples):
    """Question ids: those of intermediate difficulty in a fixed random order, then the others, the nearest to half right first."""
    middle = lambda q: 0.25 * samples <= right[q] <= 0.75 * samples  # noqa: E731
    mixed = random.Random("short:settle").sample(sorted(right), len(right))
    return sorted(mixed, key=lambda q: 0 if middle(q) else 1 + abs(right[q] - samples / 2))


def pick():
    right = {q: sum(ok for _, ok in rows) for q, rows in short_bank.table("own", s.PLAN["own"]).items()}
    chosen = order(right, s.PLAN["own"])[:s.PLAN["settle_questions"]]
    questions = {r["id"]: r for r in c.read_rows(s.ROOT / "pool" / "train.jsonl")}
    settle_labels.FORM.write_text(json.dumps({"form": "newline"}))      # the form the Settle study's check chose; the model's own way of closing
    c.write_rows(FOLDER / "questions.jsonl", [questions[q] for q in chosen])
    middle = sum(0.25 * s.PLAN["own"] <= right[q] <= 0.75 * s.PLAN["own"] for q in chosen)
    print(f"{len(chosen)} questions x {s.PLAN['own']} chains; {middle} of the questions are right in 25-75% of the replies")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("pick", "read", "label", "train"))
    parser.add_argument("--out", type=Path)
    a = parser.parse_args()
    if a.what == "pick":
        return pick()
    c.PLAN["cap_train"] = s.settings()["cap_train"]
    data = FOLDER / "questions.jsonl"
    if a.what == "read":
        return settle_labels.read(SimpleNamespace(data=data, replies=OWN, out=FOLDER, samples=s.PLAN["own"], bucket=None))
    if a.what == "label":
        return settle_labels.label(SimpleNamespace(data=data, out=FOLDER))
    from stopping import settle_train
    settle_train.RANK, settle_train.ALPHA, settle_train.TARGETS = 32, 64, ["q_proj", "k_proj", "v_proj", "o_proj", *s.LINEAR]       # whatever else was imported
    sys.argv = [sys.argv[0], "--data", str(data), "--replies", str(OWN), "--labels", str(FOLDER / "labels.jsonl"), "--samples", str(s.PLAN["own"]), "--out", str(a.out), "--seed", "0"]
    return settle_train.main()


if __name__ == "__main__":
    if main():
        chat.leave()
