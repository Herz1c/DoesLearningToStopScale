"""Sends every (question, seed) of the given benchmarks to a running `vllm serve` and stores the responses.

    python tc_bench/generate.py --model base --benches aime26,hmmt_feb26 --url http://127.0.0.1:8000
    python tc_bench/generate.py ... --limit 2 --seeds 1        # plumbing test

Writes runs/<model>/<bench>/records.jsonl, one line per response: id, seed, content (the answer after
</think>), reasoning (the thinking), finish_reason, prompt/completion tokens, seconds. Safe to stop and start
again: responses already stored are skipped. Requests go out longest benchmark first, and all seeds of one
question next to each other, so the long tail of a job is short and AA-LCR's 100k-token prompts are prefilled
once per question (prefix cache) instead of once per seed.
"""

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (BASE_MEAN_TOKENS, BENCHES, DATA, MAX_MODEL_LEN, REASONING_EFFORT, RUNS,  # noqa: E402
                    SAMPLING, request_seed)


def load_questions(bench, limit=None):
    rows = [json.loads(l) for l in open(DATA / f"{bench}.jsonl", encoding="utf-8")]
    return rows[:limit] if limit else rows


def done_keys(path):
    keys = set()
    if path.exists():
        for line in open(path, encoding="utf-8"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:        # a line cut off by a killed job
                continue
            if not r.get("error"):
                keys.add((r["id"], r["seed"]))
    return keys


async def ask(client, url, served, row, bench, seed, cap):
    body = {"model": served, "messages": row["messages"], "max_tokens": cap, "seed": request_seed(bench, row["id"], seed),
            "chat_template_kwargs": {"reasoning_effort": REASONING_EFFORT}, **SAMPLING}
    last = ""
    for attempt in range(4):
        start = time.time()
        try:
            response = await client.post(f"{url}/v1/chat/completions", json=body)
            if response.status_code == 400 and "context length" in response.text and body.get("max_tokens"):
                body.pop("max_tokens")      # the prompt leaves less than the cap: vLLM then fills the window
                continue
            response.raise_for_status()
            data = response.json()
            choice = data["choices"][0]
            message = choice["message"]
            return {"id": row["id"], "seed": seed, "content": message.get("content") or "",
                    "reasoning": message.get("reasoning_content") or message.get("reasoning") or "",
                    "finish_reason": choice.get("finish_reason"),
                    "prompt_tokens": data["usage"]["prompt_tokens"],
                    "completion_tokens": data["usage"]["completion_tokens"],
                    "max_tokens": body.get("max_tokens"), "seconds": round(time.time() - start, 1)}
        except (httpx.HTTPError, KeyError, json.JSONDecodeError) as error:
            last = f"{type(error).__name__}: {error}"[:500]
            await asyncio.sleep(10 * (attempt + 1))
    return {"id": row["id"], "seed": seed, "error": last}


async def run(arguments):
    benches = [b for b in arguments.benches.split(",") if b]
    jobs, files = [], {}
    for bench in sorted(benches, key=lambda b: -BASE_MEAN_TOKENS[b]):
        out = RUNS / arguments.model / bench
        out.mkdir(parents=True, exist_ok=True)
        files[bench] = open(out / "records.jsonl", "a", encoding="utf-8")
        have = done_keys(out / "records.jsonl")
        seeds = arguments.seeds or BENCHES[bench]["seeds"]
        cap = min(BENCHES[bench]["cap"], arguments.cap or MAX_MODEL_LEN)
        todo = [(bench, row, s, cap) for row in load_questions(bench, arguments.limit) for s in range(seeds)
                if (row["id"], s) not in have]
        print(f"{bench}: {len(todo)} to generate, {len(have)} already stored", flush=True)
        jobs += todo
        (out / "run_config.json").write_text(json.dumps({
            "model": arguments.model, "served": arguments.served, "url": arguments.url, "seeds": seeds, "cap": cap,
            "sampling": SAMPLING, "reasoning_effort": REASONING_EFFORT, "limit": arguments.limit}, indent=1))
    if not jobs:
        print("nothing to do")
        return 0

    semaphore = asyncio.Semaphore(arguments.concurrency)
    state = {"done": 0, "tokens": 0, "errors": 0, "start": time.time()}

    async def one(client, job):
        bench, row, seed, cap = job
        async with semaphore:
            record = await ask(client, arguments.url, arguments.served, row, bench, seed, cap)
        files[bench].write(json.dumps(record, ensure_ascii=False) + "\n")
        files[bench].flush()
        state["done"] += 1
        state["tokens"] += record.get("completion_tokens", 0)
        state["errors"] += bool(record.get("error"))

    async def report():
        while True:
            await asyncio.sleep(120)
            elapsed = time.time() - state["start"]
            print(f"[{time.strftime('%m-%d %H:%M')}] {state['done']}/{len(jobs)} responses, "
                  f"{state['tokens'] / elapsed:.0f} tokens/s, {state['errors']} errors", flush=True)

    timeout = httpx.Timeout(None, connect=60)
    limits = httpx.Limits(max_connections=arguments.concurrency + 8)
    async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
        reporter = asyncio.create_task(report())
        await asyncio.gather(*(one(client, job) for job in jobs))
        reporter.cancel()
    elapsed = time.time() - state["start"]
    print(f"done: {state['done']} responses, {state['tokens']} tokens in {elapsed / 3600:.2f} h "
          f"({state['tokens'] / elapsed:.0f} tokens/s), {state['errors']} errors", flush=True)
    return 1 if state["errors"] else 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="label: base, ours, thinkingcap")
    parser.add_argument("--benches", required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--served", default="tc", help="--served-model-name of the server")
    parser.add_argument("--concurrency", type=int, default=512, help="requests in flight; vLLM queues the rest")
    parser.add_argument("--limit", type=int, help="first N questions per benchmark (plumbing tests)")
    parser.add_argument("--seeds", type=int, help="override the seed count (plumbing tests)")
    parser.add_argument("--cap", type=int, help="lower the generation cap (plumbing tests)")
    sys.exit(asyncio.run(run(parser.parse_args())))


if __name__ == "__main__":
    main()
