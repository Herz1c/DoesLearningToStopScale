"""Candidate A for long reasoning: RL with a length bonus whose target depends on how hard the question is.

    python stopping/train_laser.py --split runs/4b_online --out checkpoints/4b_online/laser

After LASER-D (Liu et al. 2025, arXiv 2505.15612); the adaptation to this project is registered in
PREREGISTRATION.md ("Candidate A"). From the base model (a new LoRA), per step:

  16 training questions (drawn without replacement, seed 0) x 8 answers with the current adapter, the validation
  sampling, up to --max-tokens; graded at once.
  reward: +1 right, -0.5 wrong or capped, -1 not readable (online_common.readable); a right answer whose length
  (thinking + answer tokens) is at most the target L_d of its question's bucket gets +0.5 more.
  bucket of a question at this step, by the share of its 8 answers that are right: easy > 2/3, medium 1/3..2/3,
  hard < 1/3.
  L_d: 32 768 (the cap) until step 10; after every 10th step, the smallest l in 2 048, 3 072, ..., 32 768 with
  (share of bucket d's answers in the last 10 steps no longer than l) x c_d >= 1, c = 6 / 3 / 1 (easy / medium /
  hard). A bucket with no answers in those steps keeps its target.
  update: one on-policy policy-gradient step, advantage = reward - group mean, averaged over the generated tokens
  of the answers with a non-zero advantage (as stopping/train_grpo.py); AdamW, lr 1e-5, clip 1.0, no KL term.
  50 steps; adapters at steps 10, 20, ..., 50.

The engine and the trained model share the card (--vllm-memory). Resumable: every step saves the adapter, the
optimizer and a line in log.jsonl (with the answers' buckets and lengths, from which the targets are rebuilt).
--max-base-thinking keeps only training questions whose base mean thinking is below it (the held-out-length run);
when the questions run out, the order starts again, reshuffled.
"""

import argparse
import json
from pathlib import Path
import random
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stopping.online_common import Engine, completion, load, load_split, logprob, right, trained_model  # noqa: E402

GRID_LOW, GRID_STEP = 2048, 1024
NEED = {"easy": 6, "medium": 3, "hard": 1}


def bucket(share):
    return "easy" if share > 2 / 3 else "hard" if share < 1 / 3 else "medium"


def target(lengths, need, cap):
    """Smallest grid length l with (share of lengths <= l) * need >= 1."""
    for l in range(GRID_LOW, cap + 1, GRID_STEP):
        if sum(x <= l for x in lengths) / len(lengths) * need >= 1:
            return l
    return cap


def order(training, steps, prompts, seed):
    rng, out = random.Random(seed), []
    while len(out) < steps * prompts:
        part = list(training)
        rng.shuffle(part)
        out += part
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", type=Path, required=True, help="Folder of stopping/online_common.py --prepare")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--prompts", type=int, default=16)
    parser.add_argument("--group", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--bonus", type=float, default=0.5)
    parser.add_argument("--every", type=int, default=10, help="Steps between target updates and between saves")
    parser.add_argument("--max-tokens", type=int, default=32768)
    parser.add_argument("--max-base-thinking", type=float, help="Only training questions below this base thinking")
    parser.add_argument("--vllm-memory", type=float, default=0.45)
    parser.add_argument("--max-seqs", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    arguments = parser.parse_args()

    split = load_split(arguments.split)
    rows = load(split["data"])
    training = split["training"]
    if arguments.max_base_thinking:
        training = [q for q in training if split["base"][q]["thinking"] < arguments.max_base_thinking]
    print(f"{len(training)} training questions; {arguments.steps} steps x {arguments.prompts} x {arguments.group}", flush=True)
    queue = order(training, arguments.steps, arguments.prompts, arguments.seed)
    cap = arguments.max_tokens
    targets = {d: cap for d in NEED}

    arguments.out.mkdir(parents=True, exist_ok=True)
    log_path, history = arguments.out / "log.jsonl", []
    if log_path.exists():
        history = [json.loads(l) for l in log_path.read_text().splitlines() if l.strip()]
    done = len(history)
    if done:
        targets = history[-1]["targets_next"]
        print(f"resuming after step {done}; targets {targets}", flush=True)

    engine = Engine(cap, arguments.vllm_memory, arguments.seed, arguments.max_seqs)
    torch.manual_seed(arguments.seed)
    latest = arguments.out / "latest"
    model = trained_model("cuda", latest if done else None)
    if not done:
        model.save_pretrained(latest, safe_serialization=True)      # B = 0: the base model's answers
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=arguments.lr, weight_decay=0.0)
    if done and (arguments.out / "optimizer.pt").exists():
        optimizer.load_state_dict(torch.load(arguments.out / "optimizer.pt", map_location="cuda"))

    log = log_path.open("a")
    started = time.monotonic()
    for step in range(done, arguments.steps):
        batch = [rows[q] for q in queue[step * arguments.prompts:(step + 1) * arguments.prompts]]
        records = engine.answer(batch, arguments.group, adapter=latest, seed=arguments.seed * 1000003 + step * 7919)
        generated = time.monotonic()

        # ---- rewards
        groups = {}
        for k, r in enumerate(records):
            groups.setdefault(r["question_id"], []).append(k)
        reward, kinds = [0.0] * len(records), {}
        for q, members in groups.items():
            kind = bucket(sum(right(records[k]) for k in members) / len(members))
            kinds[q] = kind
            for k in members:
                r = records[k]
                if right(r):
                    reward[k] = 1.0 + (arguments.bonus if r["tokens"] <= targets[kind] else 0.0)
                elif r["finished"] and not r["readable"]:
                    reward[k] = -1.0
                else:
                    reward[k] = -0.5
        advantage = [0.0] * len(records)
        for members in groups.values():
            mean = sum(reward[k] for k in members) / len(members)
            for k in members:
                advantage[k] = reward[k] - mean

        # ---- one policy-gradient update, averaged over the generated tokens of the active answers
        model.train()
        active = [k for k in range(len(records)) if abs(advantage[k]) > 1e-6]
        ends = {k: completion(records[k], engine.end_id) for k in active}
        tokens = sum(len(ends[k]) for k in active) or 1
        for k in active:
            prompt = records[k]["prompt_ids"]
            ids = torch.tensor([prompt + ends[k]], device="cuda")
            logprob(model, ids, len(prompt), coefficient=-advantage[k] / tokens)
            del ids
        if active:
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        model.save_pretrained(latest, safe_serialization=True)
        torch.save(optimizer.state_dict(), arguments.out / "optimizer.pt")
        if (step + 1) % arguments.every == 0 or step + 1 == arguments.steps:
            model.save_pretrained(arguments.out / f"step{step + 1}", safe_serialization=True)

        # ---- targets for the next steps, from the answers of the last `every` steps
        seen = [(kinds[r["question_id"]], r["tokens"]) for r in records]
        entry = {"step": step + 1, "answers": [[b, n] for b, n in seen], "targets": dict(targets)}
        if (step + 1) % arguments.every == 0:
            window = [x for h in history[-(arguments.every - 1):] for x in h["answers"]] + [list(x) for x in seen]
            for d, need in NEED.items():
                lengths = [n for b, n in window if b == d]
                if lengths:
                    targets[d] = target(lengths, need, cap)
        entry["targets_next"] = dict(targets)
        by_domain = {}
        for r in records:
            by_domain.setdefault(r["domain"], []).append(r)
        entry["domains"] = {d: {"acc": round(sum(map(right, g)) / len(g), 3), "tokens": round(sum(r["tokens"] for r in g) / len(g)),
                                "thinking": round(sum(r["thinking_tokens"] for r in g) / len(g)),
                                "capped": sum(not r["finished"] for r in g),
                                "unreadable": sum(r["finished"] and not r["readable"] for r in g)}
                            for d, g in sorted(by_domain.items())}
        entry["buckets"] = {d: sum(1 for b in kinds.values() if b == d) for d in NEED}
        entry["active"], entry["mean_reward"] = len(active), round(sum(reward) / len(reward), 3)
        entry["minutes_generate"] = round((generated - started) / 60, 1)
        entry["minutes"] = round((time.monotonic() - started) / 60, 1)
        entry["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 1)    # the trainer's share of the card
        history.append(entry)
        log.write(json.dumps(entry) + "\n")
        log.flush()
        short = {k: v for k, v in entry.items() if k != "answers"}
        print(json.dumps(short), flush=True)
        started = time.monotonic()

    (arguments.out / "training_args.json").write_text(json.dumps({k: str(v) for k, v in vars(arguments).items()}
                                                                | {"training_questions": len(training)}, indent=2))
    print(f"saved {arguments.out}")


if __name__ == "__main__":
    main()
    from evaluation.chat import leave
    leave()
