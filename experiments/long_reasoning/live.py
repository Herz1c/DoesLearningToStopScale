"""First-exit dev rollout. No speculative answer probes. Retain the full sampled prefix across segments."""
import json
import time

import numpy as np

from .controller import OUT, THRESHOLDS, prefix_features
from .policy import decide, predict, vector
from .reader import ROOT, MODEL, SAMPLING, THINK_CLOSE, DOUBLE_NEWLINE, chat, digest, read, verify


def action(path, paragraphs, caps):
    ids = path["ids"]
    n = len(ids)
    if path["done"] or n >= 32768:
        return None
    if path["force"]:
        return "answer", min(32768-n, caps[path["domain"]])
    if THINK_CLOSE in ids or path["index"] == len(THRESHOLDS) or n+3>=32768:
        return "finish", 32768-n
    t = THRESHOLDS[path["index"]]
    if n < t:
        return "advance", t-n
    if ids[-1] in paragraphs and sum(t in paragraphs for t in ids) >= 2:
        return "score", 0
    return "paragraph", 32768-n


def run_wave(engine, tok, model, wave, policy, weights, paragraphs, caps):
    from vllm import SamplingParams
    started = time.monotonic()
    family = policy["family"]
    while True:
        queue, params = [], []
        for p in wave:
            op = action(p, paragraphs, caps)
            if op is None:
                continue
            if op[0] == "score":
                cut = len(p["ids"])
                state, meta = prefix_features(tok, model, p["domain"], p["prompt"], p["ids"])
                score = predict(weights, vector(meta, state.numpy(), family))
                p["streak"], take = decide(score, policy["risk"], p["streak"], policy["required"])
                p["checks"].append(dict(cut=cut, score=score.tolist(), take=bool(take), **meta))
                while p["index"] < len(THRESHOLDS) and THRESHOLDS[p["index"]] <= cut:
                    p["index"] += 1
                if take:
                    p["force"] = True
                    p["ids"].extend([THINK_CLOSE, DOUBLE_NEWLINE])
                op = action(p, paragraphs, caps)
            mode, budget = op
            key = ["live", p["q"], p["j"], len(p["ids"]), mode]
            stops = sorted(paragraphs | {THINK_CLOSE}) if mode=="paragraph" else None
            params.append(SamplingParams(**SAMPLING, max_tokens=budget, seed=int(digest(key)[:8],16)>>1,
                                         stop_token_ids=stops))
            queue.append((p,mode))
        if not queue:
            return
        inputs = [{"prompt_token_ids": p["prompt"]+p["ids"]} for p,_ in queue]
        results = engine.generate(inputs, params, use_tqdm=False)
        for (p, mode), result in zip(queue,results,strict=True):
            out = result.outputs[0]
            assert list(result.prompt_token_ids)==p["prompt"]+p["ids"]
            p["ids"].extend(out.token_ids)
            assert len(p["ids"])<=32768 and out.token_ids
            boundary = mode=="paragraph" and (out.token_ids[-1] in paragraphs or out.token_ids[-1]==THINK_CLOSE)
            if (out.finish_reason=="stop" and not boundary) or len(p["ids"])==32768 or mode in ("finish","answer"):
                p["done"] = True
                p["finished"] = out.finish_reason=="stop" and not boundary
                p["latency"] = time.monotonic()-started


def generate():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM
    from stopping.long_rollouts import CARRY
    qs = read(ROOT/"inputs/dev.jsonl")
    policy = json.loads((OUT/"policy.json").read_text())
    weights = dict(np.load(OUT/"weights.npz"))
    caps = json.loads((ROOT/"e0/reader.json").read_text())["caps"]
    base = read(ROOT/"dev/base/rollouts.jsonl")
    verify(base,qs,4)
    reuse = {(r["question_id"],r["sample"]):r for r in base}
    folder = ROOT/"dev/e1"
    folder.mkdir(exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    paragraphs = {v for k,v in tok.get_vocab().items() if k.endswith("ĊĊ")}
    assert DOUBLE_NEWLINE in paragraphs
    if not policy["never_exit"]:
        engine = LLM(model=MODEL, seed=44000, max_model_len=40960, enable_prefix_caching=True,
                     gpu_memory_utilization=.68, max_num_seqs=128, **chat.engine_options(MODEL))
        model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16,
                                                   attn_implementation="sdpa").cuda().eval()
    with (folder/"rollouts.jsonl").open("x") as f:
        for i in range(0,len(qs),20):
            wave = []
            for q in range(i,min(i+20,len(qs))):
                row = qs[q]
                for j in range(4):
                    if policy["never_exit"] or row["domain"] not in caps:
                        print(json.dumps(dict(reuse[q,j], extra_tokens=0, checks=[], reused_base=True)),file=f)
                        continue
                    wave.append(dict(q=q, j=j, domain=row["domain"], prompt=chat.prompt_ids(tok,row["prompt"]),
                                     ids=[], checks=[], done=False, force=False, streak=0, index=0))
            if wave:
                run_wave(engine,tok,model,wave,policy["selected"],weights,paragraphs,caps)
            for p in wave:
                r = qs[p["q"]]
                ids = p["ids"]
                record = {k:r[k] for k in ("source","task","answer","prompt",*CARRY) if k in r}
                record.update(question_id=p["q"],sample=p["j"],token_ids=ids,tokens=len(ids),extra_tokens=0,
                              thinking_tokens=ids.index(THINK_CLOSE)+1 if THINK_CLOSE in ids else len(ids),
                              closed=THINK_CLOSE in ids,finished=p["finished"],forced=p["force"],checks=p["checks"],
                              wave_latency=p["latency"],text=tok.decode(ids,skip_special_tokens=True))
                print(json.dumps(record),file=f)
            f.flush()
            print("dev questions", i+20)
    chat.leave()


def grade_live():
    from stopping.grading import grade
    path = ROOT/"dev/e1/rollouts.jsonl"
    rows = read(path)
    fresh = [r for r in rows if not r.get("reused_base")]
    for r,(correct,knows) in zip(fresh,grade([(r,r["text"]) for r in fresh]),strict=True):
        r.update(correct=bool(correct),knows=bool(knows))
    verify(rows,read(ROOT/"inputs/dev.jsonl"),4)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r)+"\n" for r in rows))
    tmp.replace(path)


if __name__=="__main__":
    import sys
    {"generate":generate,"grade":grade_live}[sys.argv[1]]()
