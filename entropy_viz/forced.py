"""Forced answers at the paragraph boundaries of each rollout, for (trace, scorer) pairs.

    python entropy_viz/forced.py --runs runs/entropy_4b --adapters checkpoints/4b_entropy \
        --pairs base:base grpo:grpo pilot_trace:pilot_trace base:grpo base:pilot_trace

A pair "T:S" takes the rollouts of model T (runs/entropy_4b/T/rollouts.jsonl) and lets model S, cut at a
paragraph boundary of T's thinking, close the thinking and answer (stopping/find_stop_points.py: the same
boundaries and closing as the stop search and stopping/readouts.py). "base" is the bare model; any other name is
an adapter folder under --adapters. Unlike readouts.py, which spreads 12 points, this takes every boundary up to
--points per rollout (spread evenly beyond that, the rollout's own end always kept), so the viewer can show
the answer paragraph by paragraph.

Writes runs/entropy_4b/forced/T__S.jsonl, one row per rollout: {"question_id", "sample", "cuts": [{"cut",
"right": [bool, ...], "answers": [last 400 characters, ...]}]}. Resumable per pair.
"""

import argparse
import collections
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation import chat  # noqa: E402
from stopping.grading import grade  # noqa: E402
from stopping.readouts import ANSWER_TOKENS, SAMPLING, read, spread  # noqa: E402

MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen3-4B")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--adapters", type=Path, required=True)
    parser.add_argument("--pairs", nargs="+", required=True)
    parser.add_argument("--points", type=int, default=80, help="Most boundaries per rollout")
    parser.add_argument("--samples", type=int, default=2, help="Forced answers per boundary")
    parser.add_argument("--wave", type=int, default=40, help="Rollouts per engine call")
    parser.add_argument("--max-seqs", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20261203)
    arguments = parser.parse_args()

    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    from stopping.find_stop_points import boundaries, forced_ids

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    out_dir = arguments.runs / "forced"
    out_dir.mkdir(parents=True, exist_ok=True)
    plans = []
    for pair in arguments.pairs:
        trace, scorer = pair.split(":")
        rollouts = read(arguments.runs / trace, "rollouts*.jsonl")
        path = out_dir / f"{trace}__{scorer}.jsonl"
        done = {(r["question_id"], r["sample"]) for r in read(out_dir, path.name)} if path.exists() else set()
        todo = [r for r in rollouts if (r["question_id"], r["sample"]) not in done]
        print(f"{path}: {len(done)} of {len(rollouts)} rollouts done, {len(todo)} to go", flush=True)
        if todo:
            plans.append((trace, scorer, path, todo))
    if not plans:
        return

    adapters = sorted({s for _, s, _, _ in plans if s != "base"})
    ranks = [json.loads((arguments.adapters / a / "adapter_config.json").read_text())["r"] for a in adapters]
    longest = max(len(chat.prompt_ids(tokenizer, r["prompt"])) + r["thinking_tokens"] for *_, todo in plans for r in todo)
    llm = LLM(model=MODEL, enable_prefix_caching=True, gpu_memory_utilization=0.90, seed=arguments.seed,
              max_model_len=longest + max(ANSWER_TOKENS.values()) + 64, max_num_seqs=arguments.max_seqs,
              enable_lora=bool(adapters), max_lora_rank=max(ranks or [16]), max_loras=max(1, len(adapters)),
              **chat.engine_options(MODEL))
    loras = {a: LoRARequest(a, k + 1, str((arguments.adapters / a).resolve())) for k, a in enumerate(adapters)}

    for trace, scorer, path, todo in plans:
        lora = loras.get(scorer)
        started = time.monotonic()
        with path.open("a", encoding="utf-8") as stream:
            for start in range(0, len(todo), arguments.wave):
                wave = todo[start:start + arguments.wave]
                jobs = []
                for r in wave:
                    prompt = chat.prompt_ids(tokenizer, r["prompt"])
                    for cut in spread(boundaries(tokenizer, r), arguments.points):
                        jobs.append((r, cut, forced_ids(prompt, r, cut)))
                params = [SamplingParams(**SAMPLING, n=arguments.samples, max_tokens=ANSWER_TOKENS.get(r["task"], 1024),
                                         seed=arguments.seed + 7 * r["question_id"] + cut) for r, cut, _ in jobs]
                results = llm.generate([{"prompt_token_ids": ids} for _, _, ids in jobs], params,
                                       lora_request=lora, use_tqdm=False) if jobs else []
                answers = [(r, cut, o) for (r, cut, _), result in zip(jobs, results) for o in result.outputs]
                grades = grade([(r, "</think>" + o.text) for r, _, o in answers])
                cells = collections.defaultdict(lambda: collections.defaultdict(lambda: {"right": [], "answers": []}))
                for (r, cut, o), (_, known) in zip(answers, grades):
                    cell = cells[(r["question_id"], r["sample"])][cut]
                    cell["right"].append(bool(known))
                    cell["answers"].append(o.text[-400:])
                for r in wave:
                    mine = cells.get((r["question_id"], r["sample"]), {})
                    stream.write(json.dumps({"question_id": r["question_id"], "sample": r["sample"],
                                             "cuts": [dict(cut=c, **mine[c]) for c in sorted(mine)]}) + "\n")
                stream.flush()
                print(f"{trace}:{scorer} {start + len(wave)}/{len(todo)} rollouts, {len(jobs)} boundaries, "
                      f"{(time.monotonic() - started) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
    chat.leave()
