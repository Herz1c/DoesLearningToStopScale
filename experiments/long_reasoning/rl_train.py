"""07/08 version of stopping/train_laser.py. Original optimization and sampling, rank reward and per-answer audit."""

import argparse
import json
from pathlib import Path
import random
import sys
import time

import torch
from evaluation import chat
from .rl_reward import score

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
    parser.add_argument("--bonus", type=float, choices=(0.,0.05), required=True)
    parser.add_argument("--every", type=int, default=10, help="Steps between target updates and between saves")
    parser.add_argument("--max-tokens", type=int, default=32768)
    parser.add_argument("--max-base-thinking", type=float, help="Only training questions below this base thinking")
    parser.add_argument("--vllm-memory", type=float, default=0.45)
    parser.add_argument("--max-seqs", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    arguments = parser.parse_args()
    assert arguments.group == 8 and arguments.seed in (0,6)
    assert not arguments.out.exists(), "Use a fresh output directory"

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
    engine = Engine(cap, arguments.vllm_memory, arguments.seed, arguments.max_seqs)
    open_id, close_id = chat.think_ids(engine.tokenizer)
    assert close_id == engine.close_id
    torch.manual_seed(arguments.seed)
    latest = arguments.out / "latest"
    model = trained_model("cuda")
    model.save_pretrained(latest, safe_serialization=True)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=arguments.lr, weight_decay=0.0)
    log = log_path.open("a")
    started = time.monotonic()
    for step in range(arguments.steps):
        batch = [rows[q] for q in queue[step * arguments.prompts:(step + 1) * arguments.prompts]]
        records = engine.answer(batch, arguments.group, adapter=latest, seed=arguments.seed * 1000003 + step * 7919)
        generated = time.monotonic()

        assert len(records) == arguments.prompts * arguments.group
        assert [(r["question_id"], r["sample"]) for r in records] == [
            (q["question_id"], j) for q in batch for j in range(arguments.group)]
        assert all(r["tokens"] <= cap and r["tokens"]+len(r["prompt_ids"]) <= 40960 for r in records)
        # ---- reference rewards (07)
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
                    reward[k] = 1.0
                elif r["finished"] and not r["readable"]:
                    reward[k] = -1.0
                else:
                    reward[k] = -0.5
        advantage = [0.0] * len(records)
        for members in groups.values():
            mean = sum(reward[k] for k in members) / len(members)
            for k in members:
                advantage[k] = reward[k] - mean

        reference = score(records, open_id, close_id, 0.)
        assert reward == [r["reward"] for r in reference]
        assert advantage == [r["advantage"] for r in reference]
        if arguments.bonus:
            audit = score(records, open_id, close_id, arguments.bonus)
            reward = [r["reward"] for r in audit]
            advantage = [r["advantage"] for r in audit]
        else:
            audit = reference
        assert all(abs(sum(advantage[k] for k in g)) < 1e-10 for g in groups.values())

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
        entry["graded"] = audit
        entry["active_tokens"] = sum(len(t) for t in ends.values())
        entry["eligible_groups"] = sum(any(audit[k]["rank"] is not None for k in g) for g in groups.values())
        entry["bonus_groups"] = sum(len({reward[k] for k in g if right(records[k])}) > 1 for g in groups.values())
        if arguments.bonus:
            assert entry["eligible_groups"] == entry["bonus_groups"]
            if arguments.steps == 1:
                assert entry["bonus_groups"] > 0, "Rank smoke did not differentiate correct answers"
        entry["step_seconds"] = time.monotonic() - started
        history.append(entry)
        log.write(json.dumps(entry) + "\n")
        log.flush()
        short = {k: v for k, v in entry.items() if k not in ("answers", "graded")}
        print(json.dumps(short), flush=True)
        started = time.monotonic()

    log.close()
    (arguments.out / "training_args.json").write_text(json.dumps({k: str(v) for k, v in vars(arguments).items()}
                                                                | {"training_questions": len(training)}, indent=2))
    print(f"saved {arguments.out}")


if __name__ == "__main__":
    main()
    from evaluation.chat import leave
    leave()
