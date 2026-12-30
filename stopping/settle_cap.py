"""The fixed cap: base replies cut at one budget per length bucket and made to answer. GPU, no training.

    python stopping/settle_cap.py --data L [L2] --base B [B2 ...] --state G [G2 ...] --out runs/settle/test/cap.jsonl

The budget of a bucket is the thinking length at which the cut replies have the same mean number of generated tokens as
STATE has there (G: STATE's *.grades.jsonl). A reply whose thinking is shorter than the budget stays as it is. How long
the forced answers get depends on the budget, so it is found in steps: lengths of the natural answers first, then two
replies per question, then all of them, and once more if the mean misses its target by over 2%.

Writes replies in the usual form (for stopping/settle_grade.py) and <out without .jsonl>.budget.json.
"""

import argparse
import collections
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation import chat  # noqa: E402
from stopping import settle_common as c  # noqa: E402


def mean_tokens(rows, budget, answer):
    """Mean generated tokens at a budget. rows: [(thinking, whole reply, group)]; answer: group -> forced length,
    the closing tokens included."""
    return sum(total if thinking <= budget else budget + answer[group] for thinking, total, group in rows) / len(rows)


def budget_for(rows, target, answer):
    """The largest budget whose mean does not pass the target; above every thinking length when none is needed."""
    low, high = 0, max(thinking for thinking, _, _ in rows)
    if mean_tokens(rows, high, answer) <= target:
        return high
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (middle, high) if mean_tokens(rows, middle, answer) <= target else (low, middle)
    return low


def average(pairs, default):
    groups = collections.defaultdict(list)
    for group, value in pairs:
        groups[group].append(value)
    table = collections.defaultdict(lambda: default)
    table.update({g: sum(v) / len(v) for g, v in groups.items()})
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("data", "base", "state"):
        parser.add_argument(f"--{name}", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    summary = Path(str(a.out)[:-len(".jsonl")] + ".budget.json")
    if a.out.exists() and summary.exists():
        print("already there")
        return False
    questions = {r["id"]: r for path in a.data for r in c.read_rows(path)}
    replies = c.keyed([r for path in a.base for r in c.read_rows(path) if r["id"] in questions], "base")
    state = collections.defaultdict(lambda: collections.defaultdict(list))
    for path in a.state:
        for r in c.read_rows(path):
            if r["id"] in questions:
                state[questions[r["id"]]["bucket"]][r["id"]].append(r["tokens"])
    target = {b: sum(sum(v) / len(v) for v in q.values()) / len(q) for b, q in state.items()}

    tokenizer = c.tokenizer_of()
    close_id = chat.think_ids(tokenizer)[1]
    form = json.loads((c.ROOT / "form.json").read_text())["form"]
    prompts = {q: chat.prompt_ids(tokenizer, r["prompt"]) for q, r in questions.items()}
    group = {key: (questions[key[0]]["bucket"], questions[key[0]]["domain"]) for key in replies}
    rows = collections.defaultdict(list)
    for key, r in replies.items():
        rows[group[key][0]].append((c.thinking_end(r), r["tokens"], group[key]))
    engine = c.Stream(max(len(prompts[k[0]]) + c.thinking_end(r) for k, r in replies.items()) + c.PLAN["answer_tokens"] + 64, 192)

    def answered(budget, keys):
        """Replies cut at the budgets: key -> row in the usual form."""
        starts, made = {}, {}
        for key in keys:
            r, limit = replies[key], budget[group[key][0]]
            if c.thinking_end(r) > limit:
                starts[key] = c.closing(tokenizer, r["token_ids"][:limit], form, c.FULL)
            else:
                made[key] = dict(r, cut=False)

        def done(key, output):
            ids = starts[key] + list(output.token_ids)
            made[key] = {"id": key[0], "sample": key[1], "tokens": len(ids), "closed": True, "cut": True,
                         "thinking_tokens": ids.index(close_id) + 1, "finished": output.finish_reason == "stop", "token_ids": ids}
        engine.run(((key, prompts[key[0]] + ids, dict(c.SAMPLING["test"], max_tokens=c.PLAN["answer_tokens"],
                                                      seed=c.seed_of("cap", *key))) for key, ids in starts.items()),
                   done, f"cut at {budget}", len(starts))
        return made

    def lengths(made, budget):
        return average([(group[k], r["tokens"] - budget[group[k][0]]) for k, r in made.items() if r["cut"]], 400)

    answer = average([(group[k], r["tokens"] - r["thinking_tokens"]) for k, r in replies.items() if r["finished"]], 400)
    budget = {b: budget_for(rows[b], target[b], answer) for b in rows}
    trial = answered(budget, [k for k in replies if k[1] < 2])
    for attempt in (1, 2):
        measured = lengths(trial, budget)
        answer.update(measured)
        budget = {b: budget_for(rows[b], target[b], answer) for b in rows}
        trial = answered(budget, list(replies))
        reached = {b: average([(group[k][0], r["tokens"]) for k, r in trial.items()], 0)[b] for b in rows}
        if all(abs(reached[b] / target[b] - 1) <= 0.02 or budget[b] >= max(t for t, _, _ in rows[b]) for b in rows):
            break
    c.write_rows(a.out, trial.values())
    summary.write_text(json.dumps({b: {"budget": budget[b], "state_tokens": target[b], "cap_tokens": reached[b],
                                       "cut": sum(t > budget[b] for t, _, _ in rows[b]) / len(rows[b])} for b in rows}, indent=1))
    print(summary.read_text())
    return True


if __name__ == "__main__":
    if main():
        chat.leave()
