"""E2B and E2D. Use the frozen trainer with a single adjusted target coefficient."""
import json
import math
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F
from evaluation import chat
from stopping import train_long as trainer


def coefficient(lengths):
    return math.fsum(1/n for n in lengths) / len(lengths)


def chunk_loss(logits, targets, start, first, w):
    n = len(targets)
    labels = targets[start:start+len(logits)]
    base = F.cross_entropy(logits, labels, reduction="sum") / n
    if first is None or not start <= first < start+len(logits) or w == 1/n:
        return base
    j = first-start
    return base + (w-1/n)*F.cross_entropy(logits[j:j+1], labels[j:j+1], reduction="sum")


def audit(examples, close_id):
    events = []
    for ex in examples:
        assert ex["stops"] is None
        ids = ex["ids"][ex["prompt_length"]:]
        k = ids.count(close_id)
        events.append((len(ids), ids.index(close_id) if k else None, k))
    lengths = [n for n, pos, _ in events if pos is not None]
    w = coefficient(lengths)
    total = math.fsum(1/n for n in lengths)
    assert math.isclose(w*len(lengths), total)
    stats = dict(rows=len(events), event_count=len(lengths), zero=len(events)-len(lengths),
                 multiple=sum(k>1 for _,_,k in events), w=w, weight_sum=total,
                 targets=sum(n for n,_,_ in events), bins=[])
    for lo,hi in [(0,2000),(2000,8000),(8000,32000),(32000,40001)]:
        here = [n for n,p,_ in events if p is not None and lo<=p<hi]
        at_risk = sum((p if p is not None else n)>=lo for n,p,_ in events)
        stats["bins"].append(dict(lo=lo,hi=hi,events=len(here),at_risk=at_risk,
            hazard=len(here)/at_risk if at_risk else None,
            original_share=math.fsum(1/n for n in here)/total, equal_share=len(here)*w/total))
    return stats


def main():
    original = trainer.load_rows
    stats = {}
    def load(path, tokenizer, max_length):
        examples,dropped,cut = original(path,tokenizer,max_length)
        assert not dropped and not cut and examples
        stats["close_id"] = chat.think_ids(tokenizer)[1]
        stats.update(audit(examples,stats["close_id"]))
        print("Equalized first-close weights", json.dumps(stats), flush=True)
        return examples,dropped,cut

    def trace(model, ids, prompt_length, scale):
        base, hidden = trainer.hidden_states(model,ids)
        states, targets = hidden[prompt_length-1:-1],ids[0,prompt_length:]
        indices = torch.nonzero(targets==stats["close_id"], as_tuple=True)[0]
        first = int(indices[0]) if indices.numel() else None
        def part(logits,start):
            return chunk_loss(logits,targets,start,first,stats["w"])
        loss = trainer.head_backward(base,states,part,scale)
        if not math.isfinite(loss):
            raise FloatingPointError("Nonfinite weighted loss")
        return loss, {}

    # Limit changes to this invocation. The original CLI and objective remain available.
    with patch.object(trainer,"load_rows",load), patch.object(trainer,"trace_loss",trace):
        trainer.main()


if __name__=="__main__":
    main()
