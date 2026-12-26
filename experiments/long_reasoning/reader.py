"""E0 branch sampling and offline grading. Run from the repository root."""
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import time

from evaluation import chat
from stopping.find_stop_points import boundaries, forced_ids, THINK_CLOSE, DOUBLE_NEWLINE
from stopping.grading import grade
from stopping.readouts import ANSWER_TOKENS, SAMPLING

ROOT = Path(os.environ.get("R", "runs/stop_v3"))
MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen3-4B")
OUT = ROOT / "e0"
INSTRUCTION = {"math": r"Give the final answer in \boxed{} now.",
               "code": "Give the final Python program in one code block now.",
               "choice": "Give just the final answer line with the option label now."}


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def read(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def verify(rows, questions, samples):
    seen = set()
    for r in rows:
        i, j = r["question_id"], r["sample"]
        assert 0 <= i < len(questions) and 0 <= j < samples and (i, j) not in seen
        assert all(r[k] == questions[i][k] for k in ("prompt", "domain", "answer", "task"))
        ids = r["token_ids"]
        assert 0 < len(ids) == r["tokens"] <= 32768
        assert r["closed"] == (THINK_CLOSE in ids)
        assert r["thinking_tokens"] == (ids.index(THINK_CLOSE)+1 if r["closed"] else len(ids))
        assert all(type(r[k]) is bool for k in ("correct", "finished", "knows"))
        seen.add((i, j))
    assert len(seen) == samples * len(questions)
    print("verified", len(seen), "paths, unclosed", sum(not r["closed"] for r in rows))


def plans(tok, row):
    prompt = chat.prompt_ids(tok, row["prompt"])
    ids = row["token_ids"]
    end = ids.index(THINK_CLOSE) if row["closed"] else len(ids)
    if row["closed"]:
        pos = end+1
        while pos < len(ids) and tok.decode([ids[pos]]).isspace():
            pos += 1
        exact = prompt + ids[:pos]
        current = forced_ids(prompt, row, end)
        assert exact[:len(prompt)+end+1] == current[:-1]
        yield "end", end, {"exact": exact, "current": current}, exact == current
    cut = next((i for i in boundaries(tok, row) if 2048 <= i < end), None)
    if cut is not None:
        text = tok.decode(ids[:cut], skip_special_tokens=False)
        assert text.endswith("\n\n")
        single = tok.encode(text.rstrip("\n")+"\n", add_special_tokens=False)
        note = tok.encode(INSTRUCTION[row["domain"]]+"\n", add_special_tokens=False)
        suffix = [THINK_CLOSE, DOUBLE_NEWLINE]
        yield "early", cut, {"current": forced_ids(prompt, row, cut),
                             "single": prompt+single+suffix,
                             "instruction": prompt+ids[:cut]+note+suffix}, None


def jobs(tok, rows):
    for r in rows:
        prompt = chat.prompt_ids(tok, r["prompt"])
        cap = ANSWER_TOKENS[r["task"]]
        for site, cut, variants, same in plans(tok, r):
            for variant, prefix in variants.items():
                room = min(40960-len(prefix), 32768-(len(prefix)-len(prompt)))
                for draw in range(4):
                    key = ["e0", r["question_id"], r["sample"], site, cut, variant, draw]
                    yield dict(key=key, domain=r["domain"], prompt_hash=digest(prompt),
                               prefix_hash=digest(prefix), original_hash=digest(r["token_ids"][:cut]),
                               input_ids=prefix.copy(), identical=same, seed=int(digest(key)[:8], 16) >> 1,
                               cap=cap, limit=max(0, min(4*cap, room)), clipped=room < 4*cap)


def choice_smoke(tok, llm, params):
    # The first two 00 smoke prompts cover math and code. Use the first MedQA question separately.
    q = next(q for q in read(ROOT/"inputs/e0.jsonl") if q["source"] == "medqa")
    text = q["prompt"][0]["content"]
    options = re.findall(r"^([A-D])\. (.+)$", text, re.M)
    assert len(options) == 4
    records = []
    for reverse in [False, True]:
        ordered = options[::-1] if reverse else options
        content = text.split("\n\nA. ")[0] + "\n\n" + "\n".join(
            f"{k}. {v}" for k, (_, v) in zip("ABCD", ordered))
        prompt = chat.prompt_ids(tok, [{"role": "user", "content": content+"\nReply with only the letter."}])
        prefix = prompt + tok.encode("<think>\n\n</think>\n\n", add_special_tokens=False)
        for draw in range(4):
            seed = 41500 + draw + 4*reverse
            result = llm.generate([{"prompt_token_ids": prefix}], params(**SAMPLING, seed=seed, max_tokens=16),
                                  use_tqdm=False)[0].outputs[0]
            label = result.text.strip()
            answer = dict(zip("ABCD", [k for k, _ in ordered])).get(label)
            records.append(dict(reverse=reverse, seed=seed, label=label, correct=answer == q["answer"],
                                tokens=len(result.token_ids), reason=result.finish_reason))
    (OUT/"choice_smoke.json").write_text(json.dumps(records, indent=2))


def generate(rows):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(MODEL)
    assert chat.think_ids(tok)[1] == THINK_CLOSE and chat.blank_line_ids(tok) == [DOUBLE_NEWLINE]
    llm = LLM(model=MODEL, enable_prefix_caching=True, seed=42000, max_model_len=40960,
              gpu_memory_utilization=.90, max_num_seqs=128, **chat.engine_options(MODEL))
    choice_smoke(tok, llm, SamplingParams)
    count = 0
    with (OUT/"raw.jsonl").open("x") as stream:
        for i in range(0, len(rows), 8):
            batch = list(jobs(tok, rows[i:i+8]))
            active = [b for b in batch if b["limit"]]
            start = time.monotonic()
            results = llm.generate([{"prompt_token_ids": b["input_ids"]} for b in active],
                                   [SamplingParams(**SAMPLING, max_tokens=b["limit"], seed=b["seed"])
                                    for b in active], use_tqdm=False) if active else []
            elapsed = time.monotonic()-start
            assert len(results) == len(active)
            for b, result in zip(active, results):
                out = result.outputs[0]
                ids = list(out.token_ids)
                assert list(result.prompt_token_ids) == b["input_ids"]
                b.update(ids=ids, text=tok.decode(ids, skip_special_tokens=True), reason=out.finish_reason,
                         stop_reason=out.stop_reason, post_close=len(ids), repeated=ids.count(THINK_CLOSE),
                         wave=i, wave_seconds=elapsed, wave_size=len(active))
            for b in batch:
                if not b["limit"]:
                    b.update(ids=[], text="", reason="no_room", post_close=0, repeated=0)
                print(json.dumps(b), file=stream)
            stream.flush()
            count += len(active)
            print(i, "draws", count)
    assert count <= 4800
    chat.leave()


def summarize(rows, records):
    result = {"caps": {}, "construction": {}, "fallback": ["constraint", "tool"], "domains": {},
              "draws": sum(bool(b["limit"]) for b in records),
              "inputs_sha256": hashlib.sha256((ROOT/"inputs.sha256").read_bytes()).hexdigest()}
    for domain in INSTRUCTION:
        paths = [r for r in rows if r["domain"] == domain]
        if not paths:
            result["fallback"].append(domain)
            continue
        closed = [r for r in paths if r["closed"]]
        subset = [b for b in records if b["domain"] == domain]
        report = {"unclosed": len(paths)-len(closed), "natural_full": statistics.mean(
            int(r["correct"] and r["finished"]) for r in paths),
            "early_fallbacks": len(paths)-sum(b["key"][3]=="early" for b in subset)//12,
            "different_delimiters": sum(b["identical"] is False for b in subset)//8}
        result["domains"][domain] = report
        if not closed:
            result["fallback"].append(domain)
            continue
        base = statistics.mean(int(r["correct"] and r["finished"]) for r in closed)
        report["natural_closed"] = base
        for size in ["short", "long"]:
            for name in ["current", "exact"]:
                matches = [b for b in subset if b["key"][3]=="end" and b["key"][5]==name]
                assert len(matches) == 4*len(closed)
                scores = [b[size] for b in matches]
                delta = statistics.mean(int(s["correct"]) for s in scores)-base
                report[size+"_"+name] = dict(delta_pp=100*delta, mean_tokens=statistics.mean(
                    s["tokens"] for s in scores), outcomes=dict(collections.Counter(s["outcome"] for s in scores)),
                    disagreement=statistics.mean(int(a["correct"]!=b["correct"])
                                                 for a,b in zip(scores[::2],scores[1::2])))
                if domain not in result["caps"] and delta >= -.02-1e-10:
                    result["caps"][domain] = matches[0]["cap"]*(1 if size=="short" else 4)
                    result["construction"][domain] = name
        if domain not in result["caps"]:
            result["fallback"].append(domain)
    result["decision"] = "pass" if result["caps"] else "hold"
    return result


def evaluate(rows):
    table = {(r["question_id"], r["sample"]): r for r in rows}
    records = read(OUT/"raw.jsonl")
    assert len({tuple(b["key"]) for b in records}) == len(records) <= 4800
    pairs = [(table[tuple(b["key"][1:3])], "</think>"+b["text"]) for b in records]
    verdicts = grade(pairs)
    assert len(verdicts) == len(records)
    with (OUT/"branches.jsonl").open("x") as stream:
        for b, (strict, loose) in zip(records, verdicts):
            for size, limit in [("short", b["cap"]), ("long", b["limit"])]:
                # The two caps differ only in max_tokens. Until the stop they share the same token prefix.
                finished = b["reason"] == "stop" and len(b["ids"]) <= limit
                outcome = ("unfinished" if not finished else "correct" if strict else
                           "malformed" if loose or b["repeated"] else "wrong")
                b[size] = dict(finished=finished, tokens=min(limit, len(b["ids"])),
                               correct=bool(strict and finished), knows=bool(loose and finished), outcome=outcome)
            print(json.dumps(b), file=stream)
    result = summarize(rows, records)
    (OUT/"reader.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["verify", "generate", "evaluate"])
    parser.add_argument("--split", default="e0")
    parser.add_argument("--arm", default="base")
    args = parser.parse_args()
    questions = read(ROOT/"inputs"/(args.split+".jsonl"))
    data = read(ROOT/args.split/args.arm/"rollouts.jsonl")
    verify(data, questions[:2] if args.arm=="smoke" else questions, 2 if args.split=="e0" else 4)
    if args.mode=="generate":
        generate(data)
    if args.mode=="evaluate":
        evaluate(data)
