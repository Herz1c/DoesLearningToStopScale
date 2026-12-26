"""Separate sensitivity analysis for 05 using the reader selected by E0."""
import json
import os

from evaluation import chat
from .labels import inputs, E2, ROOT
from .reader import forced_ids, digest, SAMPLING, THINK_CLOSE, DOUBLE_NEWLINE


def prepare(tok):
    policy = json.loads((ROOT/"e0/reader.json").read_text())
    assert policy["decision"] == "pass"
    assert chat.think_ids(tok)[1] == THINK_CLOSE and chat.blank_line_ids(tok) == [DOUBLE_NEWLINE]
    traces, natural = inputs()
    jobs = []
    for t in traces:
        r = natural[t["key"]]
        domain = r["domain"]
        if t["kind"] == "whole" or domain in policy["fallback"]:
            continue
        assert policy["construction"][domain] == "current"
        prefix = forced_ids(chat.prompt_ids(tok, r["prompt"]), r, t["cut"])
        limit = min(policy["caps"][domain], 40960-len(prefix), 32768-t["cut"]-2)
        assert limit > 0
        seed = int(digest(["05-fresh", t["key"], t["cut"]])[:8], 16) >> 1
        jobs.append(dict(key=t["key"], cut=t["cut"], seed=seed, limit=limit, prefix=prefix))
    assert len(jobs) == len({j["seed"] for j in jobs}) == 656
    return jobs


def main():
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    model = os.environ["BASE_MODEL"]
    jobs = prepare(AutoTokenizer.from_pretrained(model))
    out = E2/"fresh"
    out.mkdir(exist_ok=True)
    llm = LLM(model=model, seed=46000, max_model_len=40960, enable_prefix_caching=True,
              max_num_seqs=128, gpu_memory_utilization=.90, **chat.engine_options(model))
    with (out/"answers.jsonl").open("x") as stream:
        for i in range(0, len(jobs), 32):
            wave = jobs[i:i+32]
            res = llm.generate([{"prompt_token_ids": j["prefix"]} for j in wave],
                               [SamplingParams(**SAMPLING, n=4, max_tokens=j["limit"], seed=j["seed"])
                                for j in wave], use_tqdm=False)
            for j, r in zip(wave, res, strict=True):
                assert len(r.outputs) == 4
                answers = [dict(token_ids=list(o.token_ids), text=o.text, finished=o.finish_reason=="stop")
                           for o in r.outputs]
                j.pop("prefix")
                print(json.dumps(dict(**j, answers=answers)), file=stream)
            stream.flush()
            print(i+len(wave), "of", len(jobs), "cuts completed", flush=True)
    chat.leave()


if __name__ == "__main__":
    main()
