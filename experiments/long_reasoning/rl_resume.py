"""07/08 version of stopping/train_laser.py. Original optimization and sampling, rank reward and per-answer audit."""

import argparse
import gc
import os
from .rl_state import check, save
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
    assert arguments.seed == 0 and arguments.steps == 50 and arguments.prompts==16
    assert arguments.bonus == .05 and arguments.max_tokens == 32768 and arguments.lr == 1e-5
    source=Path(os.environ["RESTART"])
    device=os.environ["DEVICE"]
    assert (arguments.vllm_memory,arguments.max_seqs)=={"H200":(.70,256),"RTX":(.55,128)}[device]

    split = load_split(arguments.split)
    rows = load(split["data"])
    training = split["training"]
    if arguments.max_base_thinking:
        training = [q for q in training if split["base"][q]["thinking"] < arguments.max_base_thinking]
    print(f"{len(training)} training questions; {arguments.steps} steps x {arguments.prompts} x {arguments.group}", flush=True)
    queue = order(training, arguments.steps, arguments.prompts, arguments.seed)
    cap = arguments.max_tokens
    targets = {d: cap for d in NEED}

    history=check(source,queue)
    done=len(history)
    assert 18<=done<50
    targets=history[-1]["targets_next"]
    arguments.out.mkdir(parents=True,exist_ok=True)
    latest=source/"latest"
    if not latest.is_dir():
        latest=source
    print(f"Verified {done} steps. Resuming at {done+1} on {device}",flush=True)
    engine = Engine(cap, arguments.vllm_memory, arguments.seed, arguments.max_seqs)
    open_id, close_id = chat.think_ids(engine.tokenizer)
    assert close_id == engine.close_id
    torch.manual_seed(arguments.seed)
    model = trained_model("cuda",latest)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=arguments.lr, weight_decay=0.0)
    state=torch.load(source/"optimizer.pt",map_location="cpu",weights_only=True)
    assert len(state["state"])==len(parameters)
    for k,p in zip(state["param_groups"][0]["params"],parameters):
        assert state["state"][k]["exp_avg"].shape==p.shape
    optimizer.load_state_dict(state)
    del state
    if (source/"rng.pt").exists():
        rng=torch.load(source/"rng.pt",map_location="cpu",weights_only=True)
        torch.random.set_rng_state(rng["cpu"])
        torch.cuda.set_rng_state(rng["cuda"])
    else:
        assert done==18
        torch.manual_seed(180019)
    print("AdamW and adapter restored",flush=True)
    started = time.monotonic()
    for step in range(done,arguments.steps):
        if device=="H200" and time.time()+1500 >= int(os.environ["RL_END"]):
            print("Stopping at a complete checkpoint for RTX continuation",flush=True)
            break
        gc.collect()
        torch.cuda.empty_cache()
        print("Generating step",step+1,"trainer GiB reserved",round(torch.cuda.memory_reserved()/2**30,2),flush=True)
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
        entry["device"]=device
        entry["engine_share"]=arguments.vllm_memory
        entry["max_seqs"]=arguments.max_seqs
        history.append(entry)
        latest=save(arguments.out,model,optimizer,history,arguments)
        short = {k: v for k, v in entry.items() if k not in ("answers", "graded")}
        print(json.dumps(short), flush=True)
        started = time.monotonic()

    print("Finished through step",len(history),flush=True)


if __name__ == "__main__":
    main()
    from evaluation.chat import leave
    leave()
