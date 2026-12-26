"""05. Grade four archived or new draws, then build paired trace datasets."""
import collections
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
from unittest.mock import patch

from stopping import long_tasks
from stopping.grading import grade
from evaluation import chat

ROOT = Path(os.environ.get("R","runs/stop_v3"))
E2 = ROOT/"e2"
CAL = ROOT/"archive/runs/4b_long_cal/rollouts.jsonl"
OLD = ROOT/"archive/runs/4b_long/pilot/answers.jsonl"
ORIGINAL = E2/"original.jsonl"


def rows(path):
    with path.open() as stream:
        yield from map(json.loads,stream)


def inputs():
    traces = list(rows(ORIGINAL))
    keys = [r["key"] for r in traces]
    train = set(json.loads((ROOT/"split/split.json").read_text())["training"])
    assert len(train)==802 and len(set(keys))==len(keys)==1020
    natural = {}
    for r in rows(CAL):
        if r["question_id"] in train:
            key = f'0:{r["question_id"]}:{r["sample"]}'
            assert key not in natural
            natural[key] = r
    for t in traces:
        r = natural[t["key"]]
        assert all(t[k]==r[k] for k in ("task","source","prompt","thinking_tokens"))
        assert r["tokens"]==len(r["token_ids"]) and r["closed"]
        if t["kind"]=="whole":
            assert t["completion_ids"]==r["token_ids"] and r["finished"] and r["correct"]
        else:
            assert t["kind"]=="settled early" and t["cut"]<r["thinking_tokens"]-1
    return traces,natural


def eligible(draw, strict, cut, total, close_id, open_id):
    return bool(strict and draw["finished"] and draw["token_ids"]
                and close_id not in draw["token_ids"] and open_id not in draw["token_ids"]
                and cut+2+len(draw["token_ids"]) < total)


def whole(t, r, close_id):
    if r["finished"] and r["correct"] and r["token_ids"].count(close_id)==1:
        return dict(t,kind="whole",cut=r["thinking_tokens"],completion_ids=r["token_ids"])
    return None


def write_jsonl(path, records):
    with path.open("x") as f:
        for record in records:
            print(json.dumps(record),file=f)


def summarize(traces, natural):
    by_domain = collections.defaultdict(list)
    for t in traces:
        by_domain[natural[t["key"]]["domain"]].append(t)
    summary = {}
    for d,group in by_domain.items():
        lengths=sorted(len(t["completion_ids"]) for t in group)
        summary[d] = dict(rows=len(group),early=sum(t["kind"]=="settled early" for t in group),
                          mean=statistics.mean(lengths),p90=lengths[math.ceil(.9*len(group))-1])
    return summary


def build(fresh=False):
    from transformers import AutoTokenizer
    from stopping.train_long import load_rows
    from .weighted import audit
    tok = AutoTokenizer.from_pretrained(os.environ["BASE_MODEL"])
    open_id,close_id = chat.think_ids(tok)
    blank, = chat.blank_line_ids(tok)
    traces,natural = inputs()
    folder = E2/"fresh" if fresh else E2
    source = folder/"answers.jsonl" if fresh else OLD
    answer_rows = list(rows(source))
    answers = {a["key"]:a for a in answer_rows}
    assert len(answers)==len(answer_rows)
    policy = json.loads((ROOT/"e0/reader.json").read_text())
    pairs, keys = [], []
    for t in traces:
        k=t["key"]
        r=natural[k]
        if t["kind"]=="whole" or (fresh and r["domain"] in policy["fallback"]):
            continue
        a = answers[k]
        assert t["cut"]==a["cut"] and len(a["answers"])==4
        prefix=r["token_ids"][:t["cut"]]+[close_id,blank]
        assert t["completion_ids"][:len(prefix)]==prefix
        if not fresh:
            assert any(t["completion_ids"][len(prefix):]==x["token_ids"] for x in a["answers"])
        pairs.extend((r,"</think>"+x["text"]) for x in a["answers"])
        keys.append(k)
    print("Grading",len(pairs),"answers at",len(keys),"cuts",flush=True)
    old_run=long_tasks.run_io
    def checked_run(*args,**kwargs):
        result=old_run(*args,**kwargs)
        if any(ok is None or str(err).startswith(("sandbox:", "judge:")) for ok,err in result.values()):
            raise RuntimeError("Missing or invalid sandbox verdict")
        return result
    with patch.object(long_tasks,"run_io",checked_run):
        scores=grade(pairs)
    assert len(scores)==4*len(keys)
    passed = {k:[bool(a[0]) for a in scores[i*4:i*4+4]] for i,k in enumerate(keys)}
    write_jsonl(folder/"strict.jsonl",({"key":k,"strict":v} for k,v in passed.items()))
    left,right,decisions=[],[],[]
    for t in traces:
        k=t["key"]
        r=natural[k]
        original=t
        fallback=whole(t,r,close_id)
        decision=dict(key=k,domain=r["domain"])
        if t["kind"]=="whole":
            conservative=t
            reason="whole"
        elif k not in passed:
            assert fresh and r["domain"] in policy["fallback"]
            original=conservative=fallback
            reason="unsupported"
        else:
            draws=answers[k]["answers"]
            strict=passed[k]
            valid=[eligible(x,ok,t["cut"],r["tokens"],close_id,open_id) for x,ok in zip(draws,strict)]
            decision["eligible"]=sum(valid)
            decision["strict"]=sum(strict)
            segment=r["token_ids"][:t["cut"]]+[close_id,blank]
            good=[x["token_ids"] for x,ok in zip(draws,strict) if ok and x["finished"]]
            if fresh:
                original=dict(t,completion_ids=segment+min(good,key=len)) if good else fallback
            if all(valid):
                assert original and original["completion_ids"]==segment+min(good,key=len)
                conservative=original
                reason="retained"
            else:
                conservative=fallback
                reason="fallback"
        if conservative is None or original is None:
            decision["action"]="excluded"
        else:
            decision["action"]=reason
            left.append(original)
            right.append(conservative)
        decisions.append(decision)
    assert left and [r["key"] for r in left]==[r["key"] for r in right]
    write_jsonl(folder/"decisions.jsonl",decisions)
    reference = folder/"matched.jsonl" if fresh or len(left)!=len(traces) else ORIGINAL
    if reference!=ORIGINAL:
        write_jsonl(reference,left)
    target=folder/"conservative.jsonl"
    write_jsonl(target,right)
    counts=collections.Counter(d["action"] for d in decisions)
    result=dict(counts=dict(counts), graded_draws=len(scores),rows=len(right),
                exclusions=[d["key"] for d in decisions if d["action"]=="excluded"],
                original=str(reference),conservative=str(target),domains={},
                key_sha256=hashlib.sha256(json.dumps([r["key"] for r in right]).encode()).hexdigest())
    for domain in sorted({d["domain"] for d in decisions}):
        result["domains"][domain]=dict(collections.Counter(d["action"] for d in decisions if d["domain"]==domain))
    for label,path,records in [("control",reference,left),("filtered",target,right)]:
        examples,dropped,cut=load_rows(path,tok,40000)
        assert not dropped and not cut and len(examples)==len(right)
        result[label]=dict(lengths=summarize(records,natural),coefficients=audit(examples,close_id))
    (folder/"labels.json").write_text(json.dumps(result,indent=2))
    with (folder/"labels.sha256").open("x") as f:
        for path in [reference,target,source,folder/"strict.jsonl",folder/"decisions.jsonl",folder/"labels.json"]:
            print(hashlib.sha256(path.read_bytes()).hexdigest(),"",path,file=f)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    assert sys.argv[1:] in ([],["--fresh"])
    build(bool(sys.argv[1:]))
