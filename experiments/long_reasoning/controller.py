"""E1 data collection. Plan before decoding. Run branch, grade and features as separate processes."""
import argparse
import collections
import json
import random
import re
import time

from evaluation import chat
from stopping.find_stop_points import boundaries, forced_ids, THINK_CLOSE
from stopping.grading import grade
from .reader import ROOT, MODEL, SAMPLING, digest, read, verify

OUT = ROOT / "e1"
THRESHOLDS = (1024, 2048, 4096, 8192, 16384, 24576)


def plan():
    groups = json.loads((OUT/"split.json").read_text())
    assert [len(groups[g]) for g in ("fit", "calibration", "check")] == [225, 38, 37]
    assert sorted(sum(groups.values(), [])) == list(range(300))
    rng = random.Random(31415)
    with (OUT/"thresholds.jsonl").open("x") as stream:
        for i in range(300):
            for j in range(2):
                print(json.dumps(dict(question_id=i, sample=j, thresholds=sorted(rng.sample(THRESHOLDS, 2)))),
                      file=stream)


def cut_plan(tok, r, thresholds, policy):
    if r["domain"] not in policy["caps"]:
        return [], list(thresholds)
    ids = r["token_ids"]
    end = ids.index(THINK_CLOSE) if r["closed"] else len(ids)
    cuts = [i for i in boundaries(tok, r) if i < end and i+2 < 32768]
    chosen, missed = [], []
    for threshold in thresholds:
        point = next((i for i in cuts if i >= threshold), None)
        if point is None:
            missed.append(threshold)
        elif point not in chosen:
            chosen.append(point)
    return chosen, missed


def branches(tok, r, cut, policy):
    """The exact and current constructions at natural end both use forced_ids at an early cut."""
    prompt = chat.prompt_ids(tok, r["prompt"])
    prefix = prompt+r["token_ids"][:cut]
    answer = forced_ids(prompt, r, cut)
    assert answer[:len(prefix)] == prefix
    for draw in range(5):
        forced = draw < 4
        inp = (answer if forced else prefix).copy()
        limit = min(40960-len(inp), 32768-len(inp)+len(prompt))
        if forced:
            limit = min(limit, policy["caps"][r["domain"]])
        assert limit > 0
        key = [r["question_id"], r["sample"], cut, draw]
        yield dict(key=key, forced=forced, seed=int(digest(["e1", *key])[:8], 16) >> 1,
                   input_ids=inp, prefix_hash=digest(prefix), limit=limit, overhead=len(inp)-len(prefix))


def prefix_features(tok, model, domain, prompt, tokens):
    """Only prefix inputs are accepted. Slice the three depth outputs before retaining them."""
    import torch
    start = time.monotonic()
    size = len(model.model.layers)
    saved, hooks = {}, []
    def capture(depth):
        def hook(module, inputs, out):
            state = out[0] if isinstance(out, tuple) else out
            saved[depth] = state[0, -32:].float().clone()
        return hook
    for depth in (size//2, 3*size//4):
        hooks.append(model.model.layers[depth-1].register_forward_hook(capture(depth)))
    try:
        with torch.inference_mode():
            inputs = torch.tensor([prompt+tokens], device=model.device)
            state = model.model(input_ids=inputs, use_cache=False).last_hidden_state
            saved[size] = state[0, -32:].float().clone()
            hidden = torch.cat([x for k in sorted(saved) for x in (saved[k][-1], saved[k].mean(0))]).cpu()
            projection = time.monotonic()
            lp = model.lm_head(state[0, -32:]).float().log_softmax(-1)
            entropy = -(lp.exp()*lp).sum(-1)
            ent = [entropy[-1].item(), entropy.mean().item(), lp[-1, THINK_CLOSE].item()]
    finally:
        for hook in hooks:
            hook.remove()
    text = tok.decode(tokens[-256:]).lower()
    lexical = [len(re.findall(pattern, text)) for pattern in
               [r"\btherefore\b", r"\bwait\b", r"\bcheck\b", r"\banswer\b", r"\bmaybe\b", r"\n\n"]]
    return hidden, dict(domain=domain, elapsed_tokens=len(tokens), lexical=lexical, entropy=ent,
                        prefix_hash=digest(prompt+tokens), prefix_seconds=projection-start,
                        projection_seconds=time.monotonic()-projection, cache_bytes=0)


def collect(tok, rows, policy):
    from vllm import LLM, SamplingParams
    thresholds = {(r["question_id"], r["sample"]): r["thresholds"] for r in read(OUT/"thresholds.jsonl")}
    assert len(thresholds) == 600
    engine = LLM(model=MODEL, seed=43000, max_model_len=40960, enable_prefix_caching=True,
                 gpu_memory_utilization=.90, max_num_seqs=128, **chat.engine_options(MODEL))
    with (OUT/"cuts.jsonl").open("x") as cuts, (OUT/"raw.jsonl").open("x") as raw:
        for start in range(0, len(rows), 20):
            jobs = []
            for r in rows[start:start+20]:
                q, j = r["question_id"], r["sample"]
                chosen, missed = cut_plan(tok, r, thresholds[q, j], policy)
                print(json.dumps(dict(question_id=q, sample=j, cuts=chosen, missed=missed)), file=cuts)
                for cut in chosen:
                    jobs.extend(branches(tok, r, cut, policy))
            if not jobs:
                continue
            tick = time.monotonic()
            results = engine.generate([{"prompt_token_ids": b["input_ids"]} for b in jobs],
                                      [SamplingParams(**SAMPLING, max_tokens=b["limit"], seed=b["seed"])
                                       for b in jobs], use_tqdm=False)
            elapsed = time.monotonic()-tick
            assert len(jobs)==len(results)
            for b, result in zip(jobs, results):
                assert list(result.prompt_token_ids)==b.pop("input_ids")
                o = result.outputs[0]
                ids = list(o.token_ids)
                q, j, cut, draw = b["key"]
                b.update(ids=ids, text=tok.decode(ids, skip_special_tokens=True), reason=o.finish_reason,
                         tokens=len(ids)+b["overhead"], wave_seconds=elapsed, wave=start)
                print(json.dumps(b), file=raw)
            raw.flush()
            cuts.flush()
            print("paths", start+20)
    chat.leave()


def labels(rows):
    paths = {(r["question_id"], r["sample"]): r for r in rows}
    draws = read(OUT/"raw.jsonl")
    pairs = []
    for b in draws:
        q, j, cut, draw = b["key"]
        r = paths[q, j]
        prefix = "</think>" if b["forced"] else ""
        pairs.append((r, prefix+b["text"]))
    groups = collections.defaultdict(dict)
    with (OUT/"branches.jsonl").open("x") as stream:
        for b, (strict, loose) in zip(draws, grade(pairs), strict=True):
            q, j, cut, draw = b["key"]
            group = groups[q, j, cut]
            assert draw not in group
            b.update(correct=bool(strict and b["reason"]=="stop"), knows=bool(loose))
            group[draw] = b
            print(json.dumps(b), file=stream)
    assert len(groups) <= 1200
    with (OUT/"targets.jsonl").open("x") as stream:
        for (q, j, cut), group in groups.items():
            assert set(group)==set(range(5)) and len({b["prefix_hash"] for b in group.values()})==1
            r = paths[q, j]
            base = bool(r["correct"] and r["finished"])
            c = (int(base)+int(group[4]["correct"]))/2
            s = sum(group[i]["correct"] for i in range(4))/4
            save = (r["tokens"]-cut+group[4]["tokens"])/2-sum(group[i]["tokens"] for i in range(4))/4
            print(json.dumps(dict(key=[q,j,cut], prefix_hash=group[0]["prefix_hash"], loss=c*(1-s),
                                  rescue=(1-c)*s, saving=save, disagreement=base!=group[4]["correct"])), file=stream)


def features(tok, rows):
    import torch
    from transformers import AutoModelForCausalLM
    paths = {(r["question_id"], r["sample"]): r for r in rows}
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    states = []
    with (OUT/"features.jsonl").open("x") as stream:
        for t in read(OUT/"targets.jsonl"):
            q, j, cut = t["key"]
            r = paths[q, j]
            h, meta = prefix_features(tok, model, r["domain"], chat.prompt_ids(tok,r["prompt"]), r["token_ids"][:cut])
            assert meta["prefix_hash"]==t["prefix_hash"]
            print(json.dumps(dict(key=t["key"], **meta)), file=stream)
            states.append(h)
    assert states, "no eligible branches"
    torch.save(torch.stack(states), OUT/"states.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["plan", "branch", "labels", "features"])
    mode = parser.parse_args().stage
    if mode == "plan":
        plan()
    else:
        policy = json.loads((ROOT/"e0/reader.json").read_text())
        assert policy["decision"] == "pass" and policy["caps"]
        data = read(OUT/"base/rollouts.jsonl")
        verify(data, read(ROOT/"inputs/e1.jsonl"), 2)
        if mode == "labels":
            labels(data)
        else:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(MODEL)
            if mode == "branch":
                collect(tokenizer, data, policy)
            else:
                features(tokenizer, data)
