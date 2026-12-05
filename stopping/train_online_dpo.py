"""Candidate B for long reasoning: online preference pairs built per question, with a brake per domain.

    python stopping/train_online_dpo.py --split runs/4b_online --out checkpoints/4b_online/dpo

After the online DPO of A. le Moigne ("ThinkingCap", 2026); the adaptation to this project is registered in
PREREGISTRATION.md ("Candidate B"). The training questions are dealt (seed 0) into 8 parts with the same domain
proportions; round r takes part r:

  answers   8 per question with the adapter of the previous round (round 1: the base model), validation sampling
  brake     measured on these answers against the questions' base statistics (online_common.base_stats): a domain
            whose saving of thinking tokens reaches its cap (online_common.caps), or whose accuracy change is
            -3.0 pp or worse, gets no shorten pairs from these answers. Long brake: if this round's questions with
            base thinking of 8 000 tokens or more lose 3.0 pp or more, no shorten pairs for questions with base
            thinking of 2 000 tokens or more.
  pairs     per question, from these answers only, at most one of each kind:
            shorten - at least 2 right clean answers (right, finished, readable) and share right >= min(p0, 0.75):
                      chosen = the right clean answer with the shortest thinking among those thinking at least
                      0.4 x b; rejected = the one with the longest thinking; kept if that is at least 1.3 x the
                      chosen one's thinking
            right over shorter wrong - some right and some wrong: rejected = the wrong answer with the shortest
                      thinking; chosen = the shortest right answer thinking at least as long, else the longest right
  update    DPO, beta 0.1, reference = the base model (adapter off), 16 pairs per step, each pair once, AdamW lr
            1.4e-5 with 2 warm-up steps at the start of the run, clip 1.0; the adapter is continued across rounds.

"The brake measured on a round's answers applies to the pairs built from them" is how "held for the next round"
is implemented: the answers come from the model that the next update will change.

Per round the folder round<r>/ holds answers.jsonl, pairs.jsonl and brake.json; the adapter after round r is
saved as round<r>. Resumable by round (an unfinished round starts again from its answers when they are complete).
--max-base-thinking keeps only training questions below that base mean thinking (the held-out-length run).
"""

import argparse
import collections
import json
import math
from pathlib import Path
import random
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stopping.online_common import (Engine, completion, load, load_split, logprob, right,  # noqa: E402
                                    trained_model)

LONG, LONG_FROM, LOSS_PP = 8000, 2000, -3.0


def parts(training, base, count, seed):
    by = collections.defaultdict(list)
    for q in training:
        by[base[q]["domain"]].append(q)
    rng, out = random.Random(seed), [[] for _ in range(count)]
    k = 0
    for d in sorted(by):
        ids = sorted(by[d])
        rng.shuffle(ids)
        for q in ids:
            out[k % count].append(q)
            k += 1
    return [sorted(p) for p in out]


def brake(records, base, caps):
    """{domain: {saving, change, cap, held}}, long: {questions, change, held}."""
    per_q = collections.defaultdict(list)
    for r in records:
        per_q[r["question_id"]].append(r)
    by = collections.defaultdict(list)
    for q in per_q:
        by[base[q]["domain"]].append(q)
    table = {}
    for d, qs in sorted(by.items()):
        think = sum(r["thinking_tokens"] for q in qs for r in per_q[q]) / sum(len(per_q[q]) for q in qs)
        think_base = sum(base[q]["thinking"] for q in qs) / len(qs)
        change = 100 * sum(sum(map(right, per_q[q])) / len(per_q[q]) - base[q]["p0"] for q in qs) / len(qs)
        saving = 1 - think / max(1.0, think_base)
        cap = caps.get(d, 1.0)
        table[d] = {"questions": len(qs), "saving": round(100 * saving, 1), "cap": round(100 * cap, 1),
                    "change": round(change, 2), "held": saving >= cap or change <= LOSS_PP}
    long = [q for q in per_q if base[q]["thinking"] >= LONG]
    change = (100 * sum(sum(map(right, per_q[q])) / len(per_q[q]) - base[q]["p0"] for q in long) / len(long)) if long else 0.0
    return table, {"questions": len(long), "change": round(change, 2), "held": bool(long) and change <= LOSS_PP}


def pairs_of(records, base, held, long_held):
    """[(chosen, rejected, kind)] from one round's answers."""
    per_q = collections.defaultdict(list)
    for r in records:
        per_q[r["question_id"]].append(r)
    out = []
    for q, group in per_q.items():
        s = base[q]
        good = [r for r in group if right(r)]
        clean = sorted((r for r in good if r["readable"]), key=lambda r: r["thinking_tokens"])
        wrong = [r for r in group if not right(r)]
        share = len(good) / len(group)
        shorten_ok = not held.get(s["domain"], False) and not (long_held and s["thinking"] >= LONG_FROM)
        if shorten_ok and len(clean) >= 2 and share >= min(s["p0"], 0.75):
            longest = clean[-1]
            chosen = next((r for r in clean if r["thinking_tokens"] >= 0.4 * s["b"]), None)
            if chosen is not None and chosen is not longest and longest["thinking_tokens"] >= 1.3 * chosen["thinking_tokens"]:
                out.append((chosen, longest, "shorten"))
        if good and wrong:
            rejected = min(wrong, key=lambda r: r["thinking_tokens"])
            longer = sorted((r for r in good if r["thinking_tokens"] >= rejected["thinking_tokens"]),
                            key=lambda r: r["thinking_tokens"])
            chosen = longer[0] if longer else max(good, key=lambda r: r["thinking_tokens"])
            out.append((chosen, rejected, "right_over_wrong"))
    return out


def light(r):
    """What is written to answers.jsonl (the grading row stays out)."""
    return {k: v for k, v in r.items() if k not in ("row", "text")}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", type=Path, required=True, help="Folder of stopping/online_common.py --prepare")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1.4e-5)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--batch", type=int, default=16, help="Pairs per optimizer step")
    parser.add_argument("--max-tokens", type=int, default=32768)
    parser.add_argument("--max-base-thinking", type=float, help="Only training questions below this base thinking")
    parser.add_argument("--vllm-memory", type=float, default=0.45)
    parser.add_argument("--max-seqs", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    arguments = parser.parse_args()

    split = load_split(arguments.split)
    rows, base, caps = load(split["data"]), split["base"], split["caps"]
    training = split["training"]
    if arguments.max_base_thinking:
        training = [q for q in training if base[q]["thinking"] < arguments.max_base_thinking]
    schedule = parts(training, base, arguments.rounds, arguments.seed)
    print(f"{len(training)} training questions in {arguments.rounds} rounds of "
          f"{', '.join(str(len(p)) for p in schedule)}; caps {caps}", flush=True)

    arguments.out.mkdir(parents=True, exist_ok=True)
    state_path = arguments.out / "state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"round": 0, "step": 0}
    engine = Engine(arguments.max_tokens, arguments.vllm_memory, arguments.seed, arguments.max_seqs)
    torch.manual_seed(arguments.seed)
    latest = arguments.out / "latest"
    model = trained_model("cuda", latest if state["round"] else None)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=arguments.lr, weight_decay=0.0)
    if state["round"] and (arguments.out / "optimizer.pt").exists():
        optimizer.load_state_dict(torch.load(arguments.out / "optimizer.pt", map_location="cuda"))
    if state["round"]:
        print(f"resuming after round {state['round']} (optimizer step {state['step']})", flush=True)

    for number in range(state["round"] + 1, arguments.rounds + 1):
        folder = arguments.out / f"round{number}"
        folder.mkdir(exist_ok=True)
        started = time.monotonic()
        questions = [rows[q] for q in schedule[number - 1]]
        answers_path = folder / "answers.jsonl"
        records = None
        if answers_path.exists():
            kept = [json.loads(l) for l in answers_path.read_text().splitlines() if l.strip()]
            if len(kept) == len(questions) * arguments.samples:
                records = kept
        if records is None:
            records = engine.answer(questions, arguments.samples, adapter=latest if number > 1 else None,
                                    seed=arguments.seed * 1000003 + number * 7919)
            records = [light(r) for r in records]
            answers_path.write_text("".join(json.dumps(r) + "\n" for r in records))
        generated = time.monotonic()

        held_table, long = brake(records, base, caps)
        held = {d: v["held"] for d, v in held_table.items()}
        pairs = pairs_of(records, base, held, long["held"])
        rng = random.Random(arguments.seed * 7 + number)
        rng.shuffle(pairs)
        count = collections.Counter((base[c["question_id"]]["domain"], kind) for c, _, kind in pairs)
        (folder / "brake.json").write_text(json.dumps({"domains": held_table, "long": long,
                                                       "pairs": {f"{d}/{k}": n for (d, k), n in sorted(count.items())}}, indent=1))
        with (folder / "pairs.jsonl").open("w") as stream:
            for c, r, kind in pairs:
                stream.write(json.dumps({"question_id": c["question_id"], "kind": kind,
                                         "chosen": [c["sample"], c["thinking_tokens"]],
                                         "rejected": [r["sample"], r["thinking_tokens"]]}) + "\n")
        print(f"round {number}: {len(questions)} questions, {len(records)} answers "
              f"({(generated - started) / 60:.0f} min), {len(pairs)} pairs {dict(collections.Counter(k for *_, k in pairs))}; "
              f"brake {json.dumps(held_table)}; long {long}", flush=True)

        # ---- DPO on this round's pairs, each once
        model.train()
        losses, margins = [], []
        for start in range(0, len(pairs), arguments.batch):
            chunk = pairs[start:start + arguments.batch]
            for group in optimizer.param_groups:
                group["lr"] = arguments.lr * min(1.0, (state["step"] + 1) / arguments.warmup)
            for chosen, rejected, _ in chunk:
                sequences = []
                for r in (chosen, rejected):
                    ids = torch.tensor([r["prompt_ids"] + completion(r, engine.end_id)], device="cuda")
                    with torch.no_grad(), model.disable_adapter():
                        reference = logprob(model, ids, len(r["prompt_ids"]))
                    policy = logprob(model, ids, len(r["prompt_ids"]))
                    sequences.append((ids, len(r["prompt_ids"]), policy - reference))
                z = arguments.beta * (sequences[0][2] - sequences[1][2])
                losses.append(math.log1p(math.exp(-z)) if z > -30 else -z)
                margins.append(z)
                weight = arguments.beta / (1 + math.exp(min(z, 30))) / len(chunk)      # beta * sigmoid(-z) / pairs
                logprob(model, sequences[0][0], sequences[0][1], coefficient=-weight)    # raise the chosen answer
                logprob(model, sequences[1][0], sequences[1][1], coefficient=weight)     # lower the rejected one
                del sequences
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            state["step"] += 1
        model.save_pretrained(latest, safe_serialization=True)
        model.save_pretrained(arguments.out / f"round{number}", safe_serialization=True)
        torch.save(optimizer.state_dict(), arguments.out / "optimizer.pt")
        state["round"] = number
        state_path.write_text(json.dumps(state))
        summary = {"round": number, "pairs": len(pairs), "steps": state["step"],
                   "loss": round(sum(losses) / max(1, len(losses)), 4),
                   "margin": round(sum(margins) / max(1, len(margins)), 4),
                   "minutes": round((time.monotonic() - started) / 60, 1),
                   "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
        with (arguments.out / "log.jsonl").open("a") as log:
            log.write(json.dumps(summary | {"brake": held_table, "long": long}) + "\n")
        print(json.dumps(summary), flush=True)

    (arguments.out / "training_args.json").write_text(json.dumps({k: str(v) for k, v in vars(arguments).items()}
                                                                | {"training_questions": len(training)}, indent=2))
    print(f"saved {arguments.out}")


if __name__ == "__main__":
    main()
    from evaluation.chat import leave
    leave()
