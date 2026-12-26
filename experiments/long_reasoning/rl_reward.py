"""07/08 rewards. Group size is fixed by the caller. Ties share the mean rank."""
from collections import defaultdict


def centered(rewards, members):
    mean = sum(rewards[i] for i in members) / len(members)
    return [rewards[i] - mean for i in members]


def score(records, open_id, close_id, multiplier):
    groups = defaultdict(list)
    rows = []
    for i, r in enumerate(records):
        q = r["question_id"]
        groups[q].append(i)
        ids = r["token_ids"]
        assert len(ids) == r["tokens"] > 0
        correct = bool(r["correct"] and r["finished"])
        # Qwen3 generates its own opening tag. An additional or misplaced open is invalid.
        opens = ids.count(open_id)
        closes = ids.count(close_id)
        valid_open = opens == 0 or (opens == 1 and ids[0] == open_id)
        eligible = correct and r["readable"] and closes == 1 and valid_open
        reward = 1.0 if correct else (-1.0 if r["finished"] and not r["readable"] else -0.5)
        rows.append(dict(question_id=q, sample=r["sample"], domain=r["domain"],
                         correct=correct, strict=bool(r["correct"]), finished=r["finished"],
                         readable=r["readable"], tokens=r["tokens"], thinking=r["thinking_tokens"],
                         opens=opens, leading_open=ids[0]==open_id, closes=closes,
                         eligible=bool(eligible), rank=None, bonus=0.,
                         reward=reward))
    for members in groups.values():
        eligible = [i for i in members if rows[i]["eligible"]]
        lengths = [rows[i]["tokens"] for i in eligible]
        if len(eligible) >= 4 and len(set(lengths)) > 1:
            for i, length in zip(eligible, lengths):
                longer = sum(other > length for other in lengths)
                rank = (longer + (lengths.count(length)-1)/2) / (len(lengths)-1)
                rows[i].update(rank=rank, bonus=multiplier*rank, reward=1.+multiplier*rank)
    rewards = [row["reward"] for row in rows]
    for members in groups.values():
        for i, adv in zip(members, centered(rewards, members)):
            rows[i]["advantage"] = adv
    return rows
