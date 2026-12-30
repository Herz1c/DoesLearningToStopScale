"""The fixed cap: the base model's own replies cut at a thinking budget and made to answer. GPU (short answers only).

    python stopping/settle_cap.py --data runs/settle/lists/test.jsonl --base A.jsonl B.jsonl --state G0 G1 G2 \
        --out runs/settle/test/cap.jsonl [--at paragraph] [--seen runs/settle/test/cap.tries.jsonl]

The budget of a bucket is the thinking length at which the cut replies have the same mean number of generated tokens as
STATE has there (G: STATE's *.grades.jsonl). A reply whose thinking is shorter than the budget stays as it is.

--at token (default) cuts exactly at the budget, in the middle of a sentence if need be. --at paragraph cuts at the last
paragraph end before it: a fairer opponent, which does not lose for being interrupted at a bad moment.

The mean does not simply rise with the budget: when a reply is no longer cut, its forced answer is replaced by its own, which
may be shorter. So the mean is worked out for every budget and the closest one is taken, the largest of equally close ones.
How long forced answers get depends on the budget and is measured: first two replies per question, then all, again until the
measured mean is within 1% of STATE's (at most twelve budgets; only the buckets that still miss), closing in between a
budget that spends too much and one that spends too little as soon as there are two such. If the long bucket ends more than
2% away, this stops with an error and there is no verdict: a cap with fewer tokens than STATE would be too easy to beat. The one
exception: STATE spends more than the base itself. Then no reply is cut, and the report calls the cap not comparable.

Every cut reply is stored at once in <out>.tries.jsonl; a restart uses them, and --seen those of the first look.
"""

import argparse
import collections
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation import chat  # noqa: E402
from stopping import settle_common as c  # noqa: E402

TRIES = 12


def cut_at(budget, ends=None):
    """Where a reply is cut at a budget. ends: its paragraph ends (sorted), None to cut exactly there."""
    if ends is None or not len(ends) or ends[0] > budget:
        return budget
    return int(ends[np.searchsorted(ends, budget, "right") - 1])


def means(rows, answer):
    """Mean generated tokens at every budget 0, 1, ... longest thinking. rows: [(thinking, whole reply, group, paragraph
    ends or None)]; answer: group -> length of a forced answer, the closing tokens included."""
    longest = max(r[0] for r in rows)
    budgets, total = np.arange(longest + 1), np.zeros(longest + 1)
    for thinking, whole, group, ends in rows:
        where = budgets[:thinking]
        if ends is not None and len(ends):
            index = np.searchsorted(ends, where, "right") - 1
            where = np.where(index >= 0, np.asarray(ends)[index], where)
        total[:thinking] += where + answer[group]
        total[thinking:] += whole
    return total / len(rows)


def budget_for(rows, target, answer):
    """The budget with the mean closest to the target, the largest of equally close ones; the longest thinking (no cut at
    all) when STATE spends as much as the base or more."""
    curve = means(rows, answer)
    if target >= curve[-1]:
        return len(curve) - 1
    miss = np.abs(curve - target)
    miss[0] = np.inf
    return int(np.flatnonzero(miss <= miss.min() + 1e-6)[-1])


def next_budget(guess, seen, target):
    """The budget to measure next, or None when nothing is left to try. seen: {budget: mean tokens measured}. The guess takes
    the forced answers to be as long as at the last budget; where their length depends on the budget it can jump between two
    values for ever. So as soon as one budget is too high and one too low, the next lies between two such neighbours."""
    if not seen:
        return guess
    order = sorted(seen)
    gaps = [(b - a, a, b) for a, b in zip(order, order[1:]) if (seen[a] > target) != (seen[b] > target) and b - a > 1]
    if gaps:
        _, a, b = min(gaps)
        if a < guess < b and len(seen) < 6:
            return guess
        share = (target - seen[a]) / (seen[b] - seen[a]) if len(seen) < 6 else 0.5
        return min(b - 1, max(a + 1, round(a + (b - a) * min(0.9, max(0.1, share)))))
    if guess not in seen:
        return guess
    if all(v > target for v in seen.values()):
        new = min(order[0] - 1, int(order[0] * target / seen[order[0]]))
    elif all(v <= target for v in seen.values()):
        new = max(order[-1] + 1, int(order[-1] * target / max(1, seen[order[-1]])))
    else:
        return None             # two neighbouring budgets with STATE between them
    return new if new > 0 and new not in seen else None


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
    parser.add_argument("--at", choices=("token", "paragraph"), default="token")
    parser.add_argument("--seen", type=Path)
    a = parser.parse_args()
    stem = str(a.out)[:-len(".jsonl")]
    summary, tries = Path(stem + ".budget.json"), Path(stem + ".tries.jsonl")
    c.claim(a.out, base=[c.digest(p) for p in a.base], state=[c.digest(p) for p in a.state], at=a.at)
    if a.out.exists() and summary.exists():
        print("already there")
        return False
    questions = {r["id"]: r for path in a.data for r in c.read_rows(path) if r["bucket"] in c.BUCKETS}
    replies = c.keyed([r for path in a.base for r in c.read_rows(path) if r["id"] in questions], "base")
    state = collections.defaultdict(lambda: collections.defaultdict(list))
    for path in a.state:
        for r in c.read_rows(path):
            if r["id"] in questions:
                state[questions[r["id"]]["bucket"]][r["id"]].append(r["tokens"])
    if {q for table in state.values() for q in table} != set(questions) or {k[0] for k in replies} != set(questions):
        raise SystemExit("STATE or the base has no replies to some of the questions: no budget can be set")
    target = {b: sum(sum(v) / len(v) for v in q.values()) / len(q) for b, q in state.items()}

    tokenizer = c.tokenizer_of()
    close_id = chat.think_ids(tokenizer)[1]
    form = json.loads((c.ROOT / "form.json").read_text())["form"]
    prompts = {q: chat.prompt_ids(tokenizer, r["prompt"]) for q, r in questions.items()}
    group = {key: (questions[key[0]]["bucket"], questions[key[0]]["domain"]) for key in replies}
    ends = {key: np.array([k + 1 for k, piece in enumerate(tokenizer.convert_ids_to_tokens(r["token_ids"][:c.thinking_end(r)])) if piece.endswith("ĊĊ")])
            if a.at == "paragraph" else None for key, r in replies.items()}
    rows = collections.defaultdict(list)
    for key, r in replies.items():
        rows[group[key][0]].append((c.thinking_end(r), r["tokens"], group[key], ends[key]))

    how = dict(form=form, at=a.at, tokens=c.PLAN["cap_answer"], sampling=c.SAMPLING["test"], base=json.loads(Path(f"{a.base[0]}.made.json").read_text()))
    c.claim(tries, **how)
    if a.seen:
        c.claim(a.seen, **how)
    known = {(r["id"], r["sample"], r["budget"]): r for path in (a.seen, tries) if path for r in c.read_rows(path)}
    engine = None

    def answered(budget, keys):
        """Replies cut at the budgets: key -> row in the usual form."""
        nonlocal engine
        starts, made = {}, {}
        for key in keys:
            r, limit = replies[key], budget[group[key][0]]
            if c.thinking_end(r) <= limit:
                made[key] = dict(r, cut=0)
            elif (*key, limit) in known:
                made[key] = known[(*key, limit)]
            else:
                where = cut_at(limit, ends[key])
                starts[key] = (c.closing(tokenizer, r["token_ids"][:where], form, c.FULL), where, limit)
        if starts and engine is None:
            engine = c.Stream(max(len(prompts[k[0]]) + c.thinking_end(r) for k, r in replies.items()) + c.PLAN["cap_answer"] + 64, 192)
        with c.appender(tries) as stream:
            def done(key, output):
                ids, where, limit = starts[key]
                ids = ids + list(output.token_ids)
                made[key] = known[(*key, limit)] = {
                    "id": key[0], "sample": key[1], "budget": limit, "tokens": len(ids), "closed": True, "cut": where,
                    "thinking_tokens": ids.index(close_id) + 1, "finished": output.finish_reason == "stop", "token_ids": ids}
                stream.write(json.dumps(made[key]) + "\n")
                stream.flush()
            if starts:
                engine.run(((key, prompts[key[0]] + ids, dict(c.SAMPLING["test"], max_tokens=c.PLAN["cap_answer"], seed=c.seed_of("cap", *key)))
                            for key, (ids, _, _) in starts.items()), done, f"cut at {budget}", len(starts))
        return made

    def lengths(made):
        return average([(group[k], r["tokens"] - r["cut"]) for k, r in made.items() if r["cut"]], 400)

    # first guess: a forced answer is as long as a natural one
    answer = average([(group[k], r["tokens"] - r["thinking_tokens"]) for k, r in replies.items() if r["finished"]], 400)
    budget = {b: budget_for(rows[b], target[b], answer) for b in rows}
    answer.update(lengths(answered(budget, [k for k in replies if k[1] < 2])))
    best, open_, measured = {}, set(rows), {b: {} for b in rows}
    for _ in range(TRIES):
        budget.update({b: next_budget(budget_for(rows[b], target[b], answer), measured[b], target[b]) for b in open_})
        open_ = {b for b in open_ if budget[b] is not None}
        if not open_:
            break
        made = answered(budget, [k for k in replies if group[k][0] in open_])
        answer.update(lengths(made))
        for b in sorted(open_):
            mine = {k: r for k, r in made.items() if group[k][0] == b}
            mean = sum(r["tokens"] for r in mine.values()) / len(mine)
            # STATE spends more than the base: no cap can, so the search ends; stopping/settle_report.py calls it not comparable
            uncut = all(not r["cut"] for r in mine.values())
            miss = 0.0 if uncut and target[b] >= mean else round(abs(mean / target[b] - 1), 9)
            measured[b][budget[b]] = mean
            print(f"{b}: budget {budget[b]}, mean {mean:.0f} tokens, STATE {target[b]:.0f}", flush=True)
            if b not in best or miss < best[b][0]:
                best[b] = (miss, budget[b], mean, mine)
        open_ = {b for b in open_ if best[b][0] > 0.01}
        if not open_:
            break
    off = [b for b in rows if best[b][0] > 0.02]
    if off:
        print(f"no budget within 2% of STATE's tokens for {', '.join(off)}", flush=True)
    if "8-32k" in off and not c.SMOKE:
        raise SystemExit("the long bucket is one of them: the arms cannot be compared, so there is no verdict")
    c.write_rows(a.out, [r for b in rows for r in best[b][3].values()])
    summary.write_text(json.dumps({b: {"budget": best[b][1], "state_tokens": target[b], "cap_tokens": best[b][2],
                                       "cut": sum(bool(r["cut"]) for r in best[b][3].values()) / len(rows[b])} for b in rows}, indent=1))
    print(summary.read_text())
    return True


if __name__ == "__main__":
    if main():
        chat.leave()
