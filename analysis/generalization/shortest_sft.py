"""Round short1: fine-tune the base model on its own shortest right replies. Rules in rounds/short1/PLAN.md, all steps in
shortest_sft.sh.

    prepare                 six more base draws of the training questions: writes arms.jsonl
    choose                  which replies are trained on, and how short they are: writes chosen.jsonl
    train                   three passes, saved after each
    check-prepare, check    160 selection questions, two draws: picks the model for the test, or stops the round
    test-prepare, test      the 390 long questions of long1 and long2
"""

import argparse
import collections
import json
from pathlib import Path
import random
import time

import numpy as np

import local_gate as g
import prompt_screen as p

NAME, SEED = "short1", 20261230
DRAWS, SURE, FLOOR = 8, 4, 0.7                  # draws per question; right ones needed for "short"; limit for maths
PASSES, BATCH, MAX_LENGTH = 3, 8, 32000
OUT = p.ROOT / "checkpoints/distill" / NAME


def prepare(a):
    questions = {q: v for q, v in g.calibration("training").items() if any(map(g.is_right, v))}
    rows, rng = [], random.Random(SEED)
    for draw in range(2, DRAWS):
        part = [{**g.question(v[0]), "arm": "base, more draws", "qid": f"trn:{q}", "draw": draw} for q, v in sorted(questions.items())]
        rng.shuffle(part)
        rows += part
    g.write_rows(a.folder, rows)


def stock(a):
    """{training question: its eight base draws}."""
    assert (a.folder / "gen/.judged").exists(), "the programs of this round are not judged yet"
    asked, found = p.read(a.folder / "arms.jsonl"), collections.defaultdict(list)
    for q, v in g.calibration("training").items():
        if any(map(g.is_right, v)):
            found[q] += v
    for line in (a.folder / "gen/rollouts.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        row = asked[r["question_id"]]
        assert row["qid"].startswith("trn:") and row["prompt"] == r["prompt"]
        found[int(row["qid"][4:])].append({**r, "sample": row["draw"]})
    assert all(sorted(r["sample"] for r in v) == list(range(DRAWS)) for v in found.values())
    return found


def pick(draws):
    """(kind, the replies of one question that are trained on)."""
    right = sorted((r for r in draws if g.is_right(r) and r["finished"]), key=lambda r: r["tokens"])
    average = np.mean([r["tokens"] for r in right]) if right else 0
    usable = [r for r in right if len(r["token_ids"]) <= MAX_LENGTH]
    if len(right) < SURE:
        return "unsure", usable[len(usable) // 2:][:1]       # of two, the longer
    low = FLOOR * average if right[0]["domain"] == "math" else 0
    return "sure", [r for r in usable if r["tokens"] >= low][:2]


def choose(a):
    questions, table, out = stock(a), collections.defaultdict(list), []
    for q, draws in sorted(questions.items()):
        kind, chosen = pick(draws)
        length = np.mean([r["tokens"] for r in draws])
        for r in chosen:
            table[kind, r["domain"], "8k and more" if length >= 8000 else "below 8k"].append((r["tokens"], length))
            out.append({"question_id": q, "domain": r["domain"], "kind": kind, "sample": r["sample"], "tokens": r["tokens"],
                        "prompt": r["prompt"], "token_ids": r["token_ids"]})
    print(f"{len(questions)} questions, {len({r['question_id'] for r in out})} used, {len(out)} replies, "
          f"{sum(r['tokens'] for r in out) / 1e6:.2f}M tokens")
    print("replies trained on, and their length against the average of all eight draws (1 = no shorter):")
    for key, v in sorted(table.items()):
        print(f"  {key[0]:7s}{key[1]:11s}{key[2]:12s}{len(v):4d} replies  {np.mean([x / y for x, y in v]):.2f}")
    (a.folder / "chosen.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))


def batches(rows, passes, seed=SEED):
    """Every pass is a new order of all replies; the last incomplete batch of a pass is filled from its start."""
    out, rng = [], random.Random(seed)
    for _ in range(passes):
        order = rng.sample(rows, len(rows))
        order += order[:-len(order) % BATCH]
        out.append([order[k:k + BATCH] for k in range(0, len(order), BATCH)])
    return out


def train(a):
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer
    import distill as d
    torch.manual_seed(0)
    rows = p.read(a.folder / "chosen.jsonl")
    plan = batches(rows, a.passes)
    traces, model = d.Traces(AutoTokenizer.from_pretrained(d.MODEL), "cuda"), d.trained_model("cuda")
    parameters = [q for q in model.parameters() if q.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=a.lr, weight_decay=0.0)
    model.train()
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out / "arguments.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items()}, indent=1))
    log, started, seen, step, total = (a.out / "log.jsonl").open("a"), time.monotonic(), 0, 0, sum(map(len, plan))
    for number, part in enumerate(plan, 1):
        nll = []
        for batch in part:
            for q in optimizer.param_groups:
                q["lr"] = a.lr * min(1.0, (step + 1) / 5)
            for r in batch:
                reply = traces.reply(r)
                wanted = torch.tensor(reply, device="cuda")
                base, states = traces.states(model, traces.prompt(r), reply)
                size = (len(reply) * 2000) ** 0.5       # a reply of 2,000 tokens counts with its mean

                def loss_of(logits, start):
                    return F.cross_entropy(logits, wanted[start:start + d.LOSS_CHUNK], reduction="sum") / size

                nll.append(d.head_backward(base, states, loss_of, 1.0 / len(batch)) * size / len(reply))
                seen += len(reply)
            norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0).item()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            minutes, now = (time.monotonic() - started) / 60, float(np.mean(nll[-len(batch):]))
            log.write(json.dumps({"step": step, "pass": number, "nll": now, "norm": norm}) + "\n")
            log.flush()
            print(f"step {step}/{total} pass {number} nll per token {now:.4f}, this pass {np.mean(nll):.4f} | norm {norm:.3f} | "
                  f"{minutes:.0f} min, ~{minutes / step * (total - step):.0f} left, {seen / (60 * minutes):.0f} tokens/s", flush=True)
        model.save_pretrained(a.out / f"pass{number}", safe_serialization=True)
        print(f"pass {number}: change of the weights {change(model):.2f} (gate2_close 5.96, the RL runs 0.36)", flush=True)
    print("most memory", round(torch.cuda.max_memory_allocated() / 2 ** 30), "GB; all completed", flush=True)


def change(model):
    """Norm of the adapter's change of the weights, all layers together."""
    total = 0.0
    for m in model.modules():
        if hasattr(m, "lora_A") and "default" in m.lora_A:
            A, B = m.lora_A["default"].weight.detach().float(), m.lora_B["default"].weight.detach().float()
            total += m.scaling["default"] ** 2 * ((B.T @ B) * (A @ A.T)).sum().item()
    return total ** 0.5


def arm(number):
    return {"adapter": f"checkpoints/distill/{NAME}/pass{number}", "arm": f"{NAME}/pass{number}"}


def check_prepare(a):
    out, rng = [], random.Random(SEED)
    for draw in range(2):
        part = [{**g.question(v[0]), **arm(k), "qid": f"sel:{q}", "draw": draw}
                for q, v in sorted(g.calibration("selection").items()) for k in range(1, PASSES + 1)]
        rng.shuffle(part)
        out += part
    g.write_rows(a.folder.with_name(f"{NAME}_check"), out)


def check(a):
    found = g.generated(a.folder.with_name(f"{NAME}_check"))
    base = {f"sel:{q}": [g.draw_of(r) for r in v] for q, v in g.calibration("selection").items()}
    passed = {}
    for k in range(1, PASSES + 1):
        name = arm(k)["arm"]
        assert sorted(found[name]) == sorted(base) and all(len(v) == 2 for v in found[name].values())
        points, _, _, saved = g.compare(name, found[name], base, sorted(base))
        is_open = np.mean([x["open"] for v in found[name].values() for x in v])
        good = is_open <= 0.02 and saved >= 10 and points >= -6
        print(f"  {name}: {100 * is_open:.1f}% never close their thinking ->", "passes" if good else "DROPPED")
        if good:
            passed[k] = saved
    if not passed:
        raise SystemExit("STOP: no model passes the check")
    best = max(passed, key=passed.get)
    (a.folder / "passed.txt").write_text(str(best))
    print(f"to the test: {arm(best)['arm']}")


def long_rows(model, seed=SEED):
    """The 390 long questions of long1 and long2, three draws, for one model."""
    rows, rng = {}, random.Random(seed)
    for part in ("long1", "long2"):
        for r in p.read(p.OUT / part / "arms.jsonl"):
            if r["arm"] == f"distilled {g.START}":
                rows[r["qid"]] = {k: v for k, v in r.items() if k not in ("adapter", "arm")}
    assert len(rows) == 390, len(rows)
    out = []
    for draw in range(3):
        part = [{**rows[q], **model, "draw": draw} for q in sorted(rows)]
        rng.shuffle(part)
        out += part
    return out


def test_prepare(a):
    g.write_rows(a.folder.with_name(f"{NAME}_test"), long_rows(arm(int((a.folder / "passed.txt").read_text()))))


def test(a):
    rules(a.folder.with_name(f"{NAME}_test"))


def rules(folder):
    """Rules 1 to 3 for the one model of this folder."""
    old, new = g.old_draws(), g.generated(folder)
    (name, mine), = new.items()
    base, gate = old["base"], old["gate2_close"]
    qs = sorted(gate)
    assert len(qs) == 390 and all(len(side[q]) == 3 for side in (base, gate, mine) for q in qs)
    print("against the base")
    g.compare("gate2_close (as published)", gate, base, qs)
    points, low, high, saved = g.compare(name, mine, base, qs)
    verdict = "LOSES" if high < 0 else "HOLDS" if points >= -2 and low > -5 and saved >= 10 else "OPEN"
    print(f"  RULE 1: {verdict}")
    for part in ("math", "code"):
        g.compare(f"{name}, {part}", mine, base, [q for q in qs if mine[q][0]["domain"] == part])
    print(f"  {sum(x['open'] for q in qs for x in mine[q])} of {3 * len(qs)} replies never close their thinking")
    print("against gate2_close")
    print("  RULE 2:", "more accurate" if g.compare(name, mine, gate, qs)[1] > 0 else "not shown to be more accurate")
    print("  RULE 3:", "compare it with the prompt" if verdict == "HOLDS" else "this line ends")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = {"prepare": prepare, "choose": choose, "train": train, "check-prepare": check_prepare, "check": check,
             "test-prepare": test_prepare, "test": test}
    parser.add_argument("step", choices=steps)
    parser.add_argument("--folder", type=Path, default=p.OUT / NAME)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--passes", type=int, default=PASSES)
    parser.add_argument("--lr", type=float, default=1e-4)
    a = parser.parse_args()
    a.folder = a.folder.resolve()
    steps[a.step](a)


if __name__ == "__main__":
    main()
