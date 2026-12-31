"""Round local1: correct a wrong reply only where its reasoning goes wrong. Rules in rounds/local1/PLAN.md, all steps in
local_gate.sh.

    prepare                 two replies of gate2_close to each long training question: writes arms.jsonl
    cut --round 1           the base model finishes the wrong replies from a cut, four times; --grade judges the results
                            in a second call, when the engine is gone (its load makes the program judge unreliable)
    measure                 does the student differ from the base more where the mistake is? decides nothing
    train --mask local      one arm; --mask whole, --mask random
    check-prepare, check    the 160 selection questions, which only catch a broken model
    test-prepare, test      the 390 long questions of long1 and long2
"""

import argparse
import collections
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import prompt_screen as p  # noqa: E402

START = "gate2_close/step50"
ARMS = {"whole": "whole3", "local": "local3", "random": "random3"}
ROUNDS, DRAWS, NEEDED = 3, 4, 2                 # halvings, base continuations per cut, how many must be right
LIMIT, ENOUGH = 32768, 60
SEED = 20261229


def is_right(r):
    return bool(r["correct"] and r["closed"])


def write_rows(folder, rows):
    folder.mkdir(parents=True, exist_ok=True)
    path, text = folder / "arms.jsonl", "".join(json.dumps(r) + "\n" for r in rows)
    if (folder / "gen/rollouts.jsonl").exists() and path.read_text(encoding="utf-8") != text:
        raise SystemExit(f"{path} would change but replies for it exist")
    path.write_text(text, encoding="utf-8")
    digest = hashlib.sha256(text.encode()).hexdigest()
    (folder / "arms.sha256").write_text(f"{digest}  {path.relative_to(ROOT)}\n")
    print(f"{path}: {len(rows)} rows, {len({r['qid'] for r in rows})} questions,",
          dict(collections.Counter(r["domain"] for r in rows)))


def calibration(part):
    """{question: its two stored base replies} of one part of the split, "training" or "selection"."""
    wanted, found = set(json.loads(p.SPLIT.read_text())[part]), collections.defaultdict(list)
    for line in p.BASE["sel"].open(encoding="utf-8"):
        r = json.loads(line)
        if r["question_id"] in wanted:
            found[r["question_id"]].append(r)
    return {q: sorted(v, key=lambda r: r["sample"]) for q, v in found.items()}


def question(r):
    return {k: v for k, v in r.items() if k not in {*p.KEEP, "question_id", "sample", "closed", "text", "token_ids"}}


def prepare(a):
    rows = [{**question(v[0]), "adapter": f"checkpoints/distill/{START}", "arm": f"distilled {START}", "qid": f"trn:{q}",
             "base_right": sum(map(is_right, v)), "draw": k}
            for q, v in calibration("training").items() for k in range(2)
            if v[0]["domain"] in ("math", "code") and max(r["thinking_tokens"] for r in v) >= 8000 and any(map(is_right, v))]
    random.Random(SEED).shuffle(rows)
    write_rows(a.folder, rows)


def replies(folder):
    """The student's judged replies of this round; "line" names a reply."""
    assert (folder / "gen/.judged").exists(), "the programs of this round are not judged yet"
    asked, out = p.read(folder / "arms.jsonl"), []
    for r in p.read(folder / "gen/rollouts.jsonl"):
        row = asked[r["question_id"]]
        assert row["qid"].startswith("trn:") and row["prompt"] == r["prompt"]
        out.append({**r, "line": r["question_id"], "question_id": int(row["qid"][4:]), "base_right": row.get("base_right", 2),
                    "correct": is_right(r)})
    return out


def wrong_replies(a):
    """At most a.count wrong replies, a second one of a question only after all first ones."""
    rows = [r for r in replies(a.folder) if not r["correct"] and r["thinking_tokens"] >= 2000 and len(r["token_ids"]) <= 32000]
    random.Random(SEED).shuffle(rows)
    seen, order = collections.Counter(), []
    for r in rows:
        order.append((seen[r["question_id"]], len(order), r))
        seen[r["question_id"]] += 1
    return [r for *_, r in sorted(order, key=lambda t: t[:2])][:a.count]


def thinking_end(r):
    return r["thinking_tokens"] - (1 if r["closed"] else 0)


def state(a, rows, upto):
    """{line: [low, high, cuts]} after `upto` graded rounds: right up to low, lost by high."""
    where = {r["line"]: [0, thinking_end(r), []] for r in rows}
    for k in range(1, upto + 1):
        votes = collections.defaultdict(list)
        for b in p.read(a.folder / f"cut{k}.graded.jsonl"):
            votes[b["line"], b["cut"]].append(b["right"])
        for (line, cut), v in votes.items():
            assert len(v) == DRAWS
            where[line][2].append([cut, sum(v)])
            where[line][0 if sum(v) >= NEEDED else 1] = cut
    return where


def cut(a):
    raw, graded = a.folder / f"cut{a.round}.jsonl", a.folder / f"cut{a.round}.graded.jsonl"
    rows = wrong_replies(a)
    if a.grade:
        from stopping.grading import grade
        found, by_line = p.read(raw), {r["line"]: r for r in rows}
        verdicts = grade([(by_line[b["line"]], b["text"]) for b in found])
        out = [{k: v for k, v in b.items() if k != "text"} | {"right": bool(v[0] and b["closed"])} for b, v in zip(found, verdicts)]
        graded.write_text("".join(json.dumps(b) + "\n" for b in out))
        print(f"round {a.round}: {sum(b['right'] for b in out)}/{len(out)} continuations right")
        return
    if raw.exists():
        print(raw, "is there already")
        return
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from evaluation import chat
    model = os.environ["BASE_MODEL"]
    tokenizer = AutoTokenizer.from_pretrained(model)
    close_id, ends = chat.think_ids(tokenizer)[1], {}

    def is_end(token):
        if token not in ends:
            ends[token] = tokenizer.decode([token]).endswith("\n\n")
        return ends[token]

    where, jobs = state(a, rows, a.round - 1), []
    for r in rows:
        low, high, _ = where[r["line"]]
        cuts = [j for j in range(low + 1, high) if is_end(r["token_ids"][j - 1])]
        if cuts:
            jobs.append((r, min(cuts, key=lambda j: abs(j - (low + high) / 2))))
    llm = LLM(model=model, enable_prefix_caching=True, gpu_memory_utilization=0.90, seed=SEED, max_model_len=LIMIT + 8192,
              max_num_seqs=128, **chat.engine_options(model))
    prompts = [{"prompt_token_ids": chat.prompt_ids(tokenizer, r["prompt"]) + list(r["token_ids"][:j])} for r, j in jobs]
    params = [SamplingParams(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, n=DRAWS, max_tokens=min(a.max_tokens, LIMIT - j),
                             seed=SEED + 1000 * a.round + r["line"]) for r, j in jobs]
    started, lines, tokens = time.monotonic(), [], 0
    for (r, j), result in zip(jobs, llm.generate(prompts, params, use_tqdm=False)):
        for k, o in enumerate(result.outputs):
            new = list(o.token_ids)
            tokens += len(new)
            lines.append({"line": r["line"], "cut": j, "sample": k, "closed": close_id in new, "tokens": len(new),
                          "finished": o.finish_reason == "stop", "token_ids": new,
                          "text": tokenizer.decode(list(r["token_ids"][:j]) + new, skip_special_tokens=True)})
    raw.with_suffix(".part").write_text("".join(json.dumps(b) + "\n" for b in lines))
    raw.with_suffix(".part").rename(raw)
    print(f"round {a.round}: {len(jobs)} cuts, {tokens / 1e6:.2f}M tokens, {(time.monotonic() - started) / 60:.0f} min", flush=True)
    chat.leave()


def folders(a):
    """This round's folder, and the extra replies of the change of 29 December once their mistakes are located."""
    extra = a.folder.with_name(a.folder.name + "_extra")
    return [a.folder] + ([extra] if (extra / f"cut{ROUNDS}.graded.jsonl").exists() else [])


def located(a):
    """The wrong replies with their segment [low, high)."""
    out, unsure = [], 0
    for folder in folders(a):
        b = argparse.Namespace(**{**vars(a), "folder": folder})
        rows = wrong_replies(b)
        where = state(b, rows, ROUNDS)
        for r in rows:
            low, high, cuts = where[r["line"]]
            if low == 0 and r["base_right"] < 2:
                unsure += 1                     # perhaps the base simply fails here from the start
            elif cuts:
                out.append({**r, "low": low, "high": high, "cuts": cuts})
    return out, unsure


def random_stretch(r):
    """As long as the segment and, where there is room, not touching it."""
    size, end, rng = r["high"] - r["low"], thinking_end(r), random.Random(SEED + r["line"])
    starts = list(range(0, max(0, r["low"] - size) + 1)) if r["low"] >= size else []
    starts += list(range(r["high"], end - size + 1))
    first = rng.choice(starts) if starts else rng.randrange(0, max(1, end - size + 1))
    return first, first + size


def measure(a):
    import torch
    import torch.nn.functional as F
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import distill as d
    rows, unsure = located(a)
    size = [r["high"] - r["low"] for r in rows]
    print(f"{len(rows)} replies located, {unsure} left out (never good, base right once in two); segment {np.median(size):.0f} "
          f"tokens in the median, {np.mean([s / thinking_end(r) for s, r in zip(size, rows)]):.2f} of the thinking")
    print("eighth of the thinking in which the mistake lies:",
          np.bincount([min(7, int(4 * (r["low"] + r["high"]) / thinking_end(r))) for r in rows], minlength=8).tolist())
    print("task type:", dict(collections.Counter(r["domain"] for r in rows)))
    if len(rows) < a.enough:
        raise SystemExit(f"STOP: fewer than {a.enough} located replies")
    model = AutoModelForCausalLM.from_pretrained(d.MODEL, dtype=torch.bfloat16).to("cuda")
    model = PeftModel.from_pretrained(model, str(ROOT / "checkpoints/distill" / START)).eval()
    traces, table, own = d.Traces(AutoTokenizer.from_pretrained(d.MODEL), "cuda"), [], []
    with torch.no_grad():
        for r in rows:
            reply = traces.reply(r)[:thinking_end(r)]
            with model.disable_adapter():
                base, reference = traces.states(model, traces.prompt(r), reply)
            _, states = traces.states(model, traces.prompt(r), reply)
            kl = []
            for s in range(0, len(reply), d.LOSS_CHUNK):
                log_0 = F.log_softmax(base.lm_head(reference[s:s + d.LOSS_CHUNK]).float(), -1)
                log_s = F.log_softmax(base.lm_head(states[s:s + d.LOSS_CHUNK]).float(), -1)
                kl.append((log_0.exp() * (log_0 - log_s)).sum(-1).cpu())
            kl = torch.cat(kl).numpy()
            table.append([part.mean() for part in np.array_split(kl, 8)])
            own.append(kl[r["low"]:r["high"]].mean())
    table, own = np.array(table), np.array(own)
    eighth = np.array([min(7, int(4 * (r["low"] + r["high"]) / thinking_end(r))) for r in rows])
    other = np.array([np.mean([table[k, e] for k in range(len(rows)) if eighth[k] != e]) for e in eighth])
    i = np.random.default_rng(0).integers(0, len(rows), (10000, len(rows)))
    ends = np.percentile(own[i].mean(1) / other[i].mean(1), [2.5, 97.5])
    print(f"KL(base || student) per token: {own.mean():.4f} in the segment, {other.mean():.4f} at the same depth in other wrong "
          f"replies, ratio {own.mean() / other.mean():.2f} [{ends[0]:.2f}, {ends[1]:.2f}]")
    print("by eighth:", " ".join(f"{v:.4f}" for v in table.mean(0)))


def schedule(a):
    """The batches: the same replies in the same order for every arm."""
    import distill as d
    new, (wrong, _) = [r for folder in folders(a) for r in replies(folder)], located(a)
    right_new = [r for r in new if r["correct"] and r["finished"] and len(r["token_ids"]) <= 32000]
    right_old = [r for r in d.own_replies(p.OUT / "r8", 32000) if r["correct"] and r["thinking_tokens"] < 8000]
    rng, groups = random.Random(SEED), []
    for rows, name in ((right_new, "long questions"), (right_old, "r8")):
        chosen = d.stratified(rows, 3 * a.steps, SEED)
        chosen = [chosen[k % len(chosen)] for k in range(3 * a.steps)]
        rng.shuffle(chosen)
        groups.append(chosen)
        print(f"right replies, {name}: {len(rows)} there, {3 * a.steps} used,", dict(collections.Counter(r["domain"] for r in chosen)))
    rng.shuffle(wrong)
    print(f"wrong replies: {len(wrong)}, used {2 * a.steps / len(wrong):.1f} times each")
    return [(groups[0][3 * k:3 * k + 3] + groups[1][3 * k:3 * k + 3], [wrong[(2 * k + j) % len(wrong)] for j in range(2)])
            for k in range(a.steps)]


def train(a):
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer
    import distill as d
    torch.manual_seed(0)
    batches, bins = schedule(a), len(d.DEPTHS)
    traces = d.Traces(AutoTokenizer.from_pretrained(d.MODEL), "cuda")
    model = d.trained_model("cuda", ROOT / "checkpoints/distill" / START)
    parameters = [q for q in model.parameters() if q.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=a.lr, weight_decay=0.0)
    model.train()
    out = a.out or ROOT / "checkpoints/distill" / ARMS[a.mask]
    out.mkdir(parents=True, exist_ok=False)
    (out / "arguments.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items()}, indent=1))
    log, started, seen = (out / "log.jsonl").open("a"), time.monotonic(), 0

    def add_gradient(r, strength, position_weight, stop_mask):
        """KL(target || student) of one reply with a weight per position; strength 0 = the target is the base itself."""
        reply = traces.reply(r)
        with torch.no_grad(), model.disable_adapter():
            base, reference = traces.states(model, traces.prompt(r), reply)
            taught = traces.states(model, traces.prompt(r, "v1_direct"), reply)[1] if strength else reference
        base, states = traces.states(model, traces.prompt(r), reply)
        thinking = torch.arange(len(reply), device="cuda") < r["thinking_tokens"]
        seen_kl = torch.zeros(2, device="cuda")

        def part(logits, start):
            s = slice(start, start + d.LOSS_CHUNK)
            log_p = F.log_softmax(logits, dim=-1)
            with torch.no_grad():
                log_0 = F.log_softmax(base.lm_head(reference[s]).float(), dim=-1)
                log_c = F.log_softmax(base.lm_head(taught[s]).float(), dim=-1)
                log_t = d.target(log_0, log_c, strength, traces.close_id, thinking[s], "prompt", 0.0, 2.0)
            kl = (log_t.exp() * (log_t - log_p)).sum(-1)
            on = position_weight[s] > 0
            seen_kl.add_(torch.stack([(kl.detach() * on).sum(), on.sum()]))
            stop = (d.stop_kl(log_t[:, traces.close_id], log_p[:, traces.close_id]) * stop_mask[s]).sum()
            return (kl * position_weight[s]).sum() + 0.2 / 8 * stop

        return d.head_backward(base, states, part, 1.0), (seen_kl[0] / seen_kl[1].clamp(min=1)).item()

    for step, (right, wrong) in enumerate(batches):
        jobs = []
        counts = torch.stack([torch.cat([torch.bincount(d.depth_index(r["thinking_tokens"], "cpu"), minlength=bins).float(),
                                         torch.tensor([float(len(traces.reply(r)) - r["thinking_tokens"])])]) for r in right])
        present = int((counts[:, :-1].sum(0) > 0).sum())
        share = torch.where(counts > 0, 1.0 / (counts.clamp(min=200) * (counts > 0).sum(0).clamp(min=1) * present), 0.0)
        share[:, -1] *= present * 0.5                               # as before: the answers together count 0.5
        share[:, :-1] *= len(right) / 8                             # wrong replies have the rest of the thinking's weight
        for r, w in zip(right, share):
            n = len(traces.reply(r))
            index = d.depth_index(n, "cpu")
            index[r["thinking_tokens"]:] = bins
            jobs.append((r, 1.0 if r["domain"] in ("constraint", "tool") else 2.0, w[index], torch.arange(n) < r["thinking_tokens"]))
        for r in wrong:
            n, (low, high) = len(traces.reply(r)), {"whole": (0, r["thinking_tokens"]), "local": (r["low"], r["high"]),
                                                    "random": random_stretch(r)}[a.mask]
            on = (torch.arange(n) >= low) & (torch.arange(n) < high)
            index = d.depth_index(n, "cpu")
            held = torch.bincount(index[on], minlength=bins).float()
            weight = torch.where(held > 0, 1.0 / (held.clamp(min=1) * (held > 0).sum()), 0.0)[index] * on / 8
            jobs.append((r, 0.0, weight, on))
        for g in optimizer.param_groups:
            g["lr"] = a.lr * min(1.0, (step + 1) / 5)
        total, kls = 0.0, []
        for r, strength, weight, stop_mask in jobs:
            loss, kl = add_gradient(r, strength, weight.to("cuda"), stop_mask.to("cuda"))
            total += loss
            kls.append(kl)
            seen += len(r["token_ids"])
        norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0).item()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        minutes = (time.monotonic() - started) / 60
        row = {"step": step + 1, "loss": total, "norm": norm, "kl_right": float(np.mean(kls[:-2])), "kl_wrong": float(np.mean(kls[-2:]))}
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(f"step {step + 1}/{a.steps} loss {total:.4f} norm {norm:.3f} | kl to target: right {row['kl_right']:.4f}, wrong, where "
              f"corrected {row['kl_wrong']:.4f} | {minutes:.0f} min, ~{minutes / (step + 1) * (a.steps - step - 1):.0f} left, "
              f"{seen / (60 * minutes):.0f} tokens/s", flush=True)
        if step + 1 == a.steps:
            model.save_pretrained(out / f"step{step + 1}", safe_serialization=True)
    print("all completed", flush=True)


def draw_of(r):
    return {**{k: r[k] for k in p.KEEP}, "correct": is_right(r), "open": not r["closed"]}


def generated(folder):
    assert (folder / "gen/.judged").exists(), f"the programs of {folder} are not judged yet"
    asked, found = p.read(folder / "arms.jsonl"), collections.defaultdict(lambda: collections.defaultdict(list))
    for r in p.read(folder / "gen/rollouts.jsonl"):
        row = asked[r["question_id"]]
        assert row["prompt"] == r["prompt"]
        found[row["arm"]][row["qid"]].append({**draw_of(r), "domain": row["domain"]})
    return found


def trained(name):
    return {"adapter": f"checkpoints/distill/{name}/step50", "arm": name}


def compare(name, one, other, qs):
    """Points and tokens of `one` against `other`, {qid: draws} each, bootstrap over questions."""
    right = np.array([100 * (p.mean(one[q], "correct") - p.mean(other[q], "correct")) for q in qs])
    tokens = np.array([[p.mean(s[q], "tokens") for s in (one, other)] for q in qs])
    i = np.random.default_rng(0).integers(0, len(qs), (10000, len(qs)))
    low, high = np.percentile(right[i].mean(1), [2.5, 97.5])
    sums = tokens[i].sum(1)
    saved, ends = 100 * (1 - tokens[:, 0].sum() / tokens[:, 1].sum()), np.percentile(100 * (1 - sums[:, 0] / sums[:, 1]), [2.5, 97.5])
    print(f"  {name:32s} n={len(qs):3d} {100 * np.mean([p.mean(one[q], 'correct') for q in qs]):5.1f}% right | {right.mean():+5.1f} "
          f"[{low:+5.1f}, {high:+5.1f}] points | {saved:5.1f} [{ends[0]:5.1f}, {ends[1]:5.1f}] % tokens saved")
    return right.mean(), low, high, saved


def check_prepare(a):
    rows = [{**question(v[0]), **trained(name), "qid": f"sel:{q}"} for q, v in calibration("selection").items() for name in a.names]
    random.Random(SEED).shuffle(rows)
    write_rows(a.folder.with_name("local1_check"), rows)


def check(a):
    found, base = generated(a.folder.with_name("local1_check")), {f"sel:{q}": [draw_of(r) for r in v]
                                                                  for q, v in calibration("selection").items()}
    passed = []
    for name in a.names:
        points, _, _, saved = compare(name, found[name], base, sorted(found[name]))
        is_open = np.mean([d["open"] for v in found[name].values() for d in v])
        good = is_open <= 0.02 and saved >= 15 and points >= -10
        print(f"  {name}: {100 * is_open:.1f}% never close their thinking ->", "passes" if good else "DROPPED")
        passed += [name] if good else []
    (a.folder / "passed.txt").write_text(",".join(passed))
    if not passed:
        raise SystemExit("STOP: no arm passes the check")


def test_prepare(a):
    names, rows, rng = (a.folder / "passed.txt").read_text().split(","), {}, random.Random(SEED)
    for part in ("long1", "long2"):
        for r in p.read(p.OUT / part / "arms.jsonl"):
            if r["arm"] == f"distilled {START}":
                rows[r["qid"]] = {k: v for k, v in r.items() if k not in ("adapter", "arm")}
    assert len(rows) == 390, len(rows)
    out = []
    for draw in range(3):                       # one wave of the generator is one draw of every arm
        wave = [{**rows[q], **trained(name), "draw": draw} for q in sorted(rows) for name in names]
        rng.shuffle(wave)
        out += wave
    write_rows(a.folder.with_name("local1_test"), out)


def old_draws():
    """{"base" or "gate2_close": {qid: three draws}} on the 390 long questions."""
    sides = collections.defaultdict(lambda: collections.defaultdict(list))
    for part in ("long1", "long2"):
        for arm, qs in generated(p.OUT / part).items():
            for q, draws in qs.items():
                sides[{"base, compared": "base", f"distilled {START}": "gate2_close"}.get(arm, "")][q] += draws
    for part in ("e0", "e1"):                   # stored draw 1 is their third base draw, as in long_test.py
        for r in p.read(p.STOP / part / "base/rollouts.jsonl"):
            if r["sample"] == 1 and f"{part}:{r['question_id']}" in sides["gate2_close"]:
                sides["base"][f"{part}:{r['question_id']}"].append(draw_of(r))
    return sides


def test(a):
    sides = old_draws()
    qs = sorted(sides["gate2_close"])
    new = generated(a.folder.with_name("local1_test"))
    assert len(qs) == 390 and all(len(side[q]) == 3 for side in (sides["base"], sides["gate2_close"], *new.values()) for q in qs)
    domain = {q: new[next(iter(new))][q][0]["domain"] for q in qs}
    print("against the base")
    compare("gate2_close (as published)", sides["gate2_close"], sides["base"], qs)
    for name in sorted(new):
        points, low, high, saved = compare(name, new[name], sides["base"], qs)
        verdict = "LOSES" if high < 0 else "HOLDS" if points >= -2 and low > -5 and saved >= 20 else "OPEN"
        print(f"  RULE 1, {name}: {verdict}")
        for d in ("math", "code"):
            compare(f"{name}, {d}", new[name], sides["base"], [q for q in qs if domain[q] == d])
        print(f"  {name}: {sum(x['open'] for q in qs for x in new[name][q])} of {3 * len(qs)} replies never close their thinking")
    print("against gate2_close")
    better = [name for name in sorted(new) if compare(name, new[name], sides["gate2_close"], qs)[1] > 0]
    print("  RULE 3:", f"better than gate2_close: {', '.join(better)}" if better else "neither is better than gate2_close; this line ends")
    if {"local3", "whole3"} <= set(new):
        print("local3 against whole3")
        print("  RULE 2:", "aiming helps; run random3" if compare("local3", new["local3"], new["whole3"], qs)[1] > 0
              else "aiming the correction is not shown to help")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = {"prepare": prepare, "cut": cut, "measure": measure, "train": train, "check-prepare": check_prepare, "check": check,
             "test-prepare": test_prepare, "test": test}
    parser.add_argument("step", choices=steps)
    parser.add_argument("--folder", type=Path, default=p.OUT / "local1")
    parser.add_argument("--round", type=int, choices=range(1, ROUNDS + 1))
    parser.add_argument("--grade", action="store_true")
    parser.add_argument("--count", type=int, default=100, help="wrong replies to locate")
    parser.add_argument("--enough", type=int, default=ENOUGH)
    parser.add_argument("--max-tokens", type=int, default=LIMIT)
    parser.add_argument("--mask", choices=ARMS)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--names", type=lambda s: s.split(","), default=["local3", "whole3"])
    a = parser.parse_args()
    a.folder = a.folder.resolve()
    steps[a.step](a)


if __name__ == "__main__":
    main()
