"""The questions: new ones, clear of every earlier study and of the candidates of the Settle study. Processor only.

    python stopping/short_pools.py prepare      # weights, MATH-500 and AIME (needs a network)
    python stopping/short_pools.py draw         # <root>/pool/dev.jsonl and train.jsonl

SETTLE_RUN is the folder runs/settle of the Settle study: its candidates (test, test2) are left out here. SOURCES and data/ as there.
"""

import argparse
import collections
import os
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stopping import short_common as s  # noqa: E402
from stopping import settle_common as c, settle_lists as lists  # noqa: E402


def prepare():
    c.CONFSFT = (".", None)         # that model belongs to the other study
    lists.avoid()


def candidates_of_settle():
    where = os.environ.get("SETTLE_RUN")
    if not where:
        if c.SMOKE:
            return []
        raise SystemExit("SETTLE_RUN is not set: the folder runs/settle of the Settle study, whose candidates must not be used here")
    found = [Path(where) / kind / "candidates.jsonl" for kind in ("test", "test2")]
    gone = [str(p) for p in found if not p.exists()]
    if gone:
        raise SystemExit(f"missing: {', '.join(gone)}")
    return found


def draw():
    out = s.ROOT / "pool"
    if (out / "train.jsonl").exists():
        return print("already there")
    from stopping import long_tasks as lt
    sources = os.environ.get("SOURCES", "")
    if not Path(sources).is_dir() or not sources:
        raise SystemExit(f"the sources of the questions are missing: SOURCES={sources}")
    paths, absent = lists.earlier()
    against = lists.public() + paths + candidates_of_settle()
    drop = lists.overlap(against)
    want = {d: s.PLAN["dev"].get(d, 0) + s.PLAN["train"].get(d, 0) for d in s.PLAN["dev"]}
    built = {"math": lt.math_rows(sources, want["math"] * 5 // 4, random.Random("short:math"), drop),
             "code": lt.code_rows(sources, want["code"] * 5 // 4, random.Random("short:code"), drop, lists.reference_judge),
             "choice": lt.choice_rows(sources, want["choice"] * 7 // 4 + 4, random.Random("short:choice"), drop, None)}
    made = {"dev": [], "train": []}
    for domain, rows in built.items():
        rows = list({r["id"]: r for r in (lists.plain(r, domain) for r in rows) if not drop(lists.question_text(r))}.values())
        random.Random(f"short:order:{domain}").shuffle(rows)
        rows = lists.without_twins(rows)
        first = rows[:s.PLAN["dev"][domain]]
        rest = lists.clear_of(first, rows[len(first):])[:s.PLAN["train"].get(domain, 0)]
        short = {n: (len(r), w) for n, r, w in (("dev", first, s.PLAN["dev"][domain]), ("train", rest, s.PLAN["train"].get(domain, 0))) if len(r) < w}
        if short and not c.SMOKE:
            raise SystemExit(f"too few {domain} questions: {short}")
        made["dev"] += first
        made["train"] += rest
        print(f"{domain}: {len(first)} dev, {len(rest)} train", dict(collections.Counter(r["part"] for r in first + rest)))
    c.write_rows(out / "against.jsonl", [{"file": str(p), "sha256": c.digest(p)} for p in against] + [{"absent": absent}])
    for name, rows in made.items():         # "train" last: when it is there, both are
        random.Random(f"short:mix:{name}").shuffle(rows)
        c.write_rows(out / f"{name}.jsonl", rows)
    print(f"{len(made['dev'])} dev and {len(made['train'])} train questions, clear of {len(against)} files" + (f"; NOT of {absent}" if absent else ""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("prepare", "draw"))
    {"prepare": prepare, "draw": draw}[parser.parse_args().what]()
