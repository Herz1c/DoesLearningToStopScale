"""Stages 0c and 1 of REPORT.md, on the base model's stored calibration replies (nothing is generated here).

    python analysis/generalization/distill.py score --arms v1_direct,half --out runs/distill/score_prompts.json
    python analysis/generalization/distill.py train --arm half --out checkpoints/distill/half_a1
    python analysis/generalization/distill.py score --adapters checkpoints/distill/half_a1/step50 --out ...
    python analysis/generalization/distill.py scale --adapter checkpoints/distill/half_a1/step50 --by 0.5,1.5
                                            # copies step50x0.5 and step50x1.5: the same change, weaker and stronger

Notation: x the question, c the instruction, h the reply so far, p0 the base model.

train   The student sees x and is pulled towards the base model that sees c and x, at every thinking token of a stored
        base reply:  score(v) = log p0(v|x,h) + a [log p0(v|c,x,h) - log p0(v|x,h)],  except that the probability of
        </think> is held at p0(</think>|x,h) and the rest is renormalised ("pinned"). So the student is never taught
        to stop earlier in a given state, only to write differently. After </think> the target is p0 itself.
        Loss = KL(target || student). Thinking depths 0-1k, 1-4k, 4-8k, 8-16k and above 16k count equally, however few
        tokens the deep ones have.
        --close prompt holds </think> at p0(</think>|c,x,h) instead, --close free lets it follow a like any token.
        "base" breaks down where the prompted model is done and the base is not: nothing but </think> is likely there
        under c, so pinning it leaves the target to stray tokens (pin_target.py). --cap limits how far a > 1 may raise
        a token beyond the prompted model.
        An arm may also be a word penalty, or a prompt and a penalty ("half+soft1", see prompt_screen.py): the penalty
        is subtracted from the score of those words before the target is normalised.
        --replies runs/prompt_screen/r5 trains on the student's own replies to training questions that the base solves
        (stage 1c), usually with --start. Where the student was wrong the target uses --wrong-a (0: the base model
        itself, i.e. "here you were too brief") and those replies fill --wrong-share of every batch. --a-by code=2
        gives a domain its own a for right replies. Within a depth every reply then counts equally, not every token, or
        a 200-token reply would hardly matter next to long ones. A second folder (r8,r5) adds its wrong replies only.
        --stop-weight adds, per reply, the sum over its thinking of the KL of the stop decision alone, </think> or not:
        the KL between the stopping times of target and student on that reply. The place where the thinking ends is one
        token in thousands, so without this term the student may miss it.

score   For a prompt or an adapter, on held-out replies, per depth and per length of the reply:
        kl            KL(variant || p0), nats per token
        close share   the part of it that sits in the decision to write </think>
        words         probability that a paragraph opens with a re-checking word, variant minus p0
        stop ratio    expected thinking length if only the probability of </think> changed, relative to p0 on the same
                      replies, with the sampler's top-k and top-p applied. Well under 1 for long replies and about 1 for
                      short ones is a clock; the same value everywhere is a rate.
"""

import argparse
import collections
import json
import math
from pathlib import Path
import random
import shutil
import sys
import time

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluation import chat  # noqa: E402
from prompt_screen import OPENERS, PENALTIES, parts_of, with_instruction  # noqa: E402
from stopping.online_common import MODEL, SAMPLING, trained_model  # noqa: E402
from stopping.train_long import LOSS_CHUNK, head_backward, hidden_states  # noqa: E402

CAL = ROOT / "runs/stop_v3/archive/runs/4b_long_cal/rollouts.jsonl"
SPLIT = ROOT / "runs/stop_v3/split/split.json"
DEPTHS = (0, 1000, 4000, 8000, 16000)
LENGTHS = ((0, 2000, "<2k"), (2000, 8000, "2-8k"), (8000, 16000, "8-16k"), (16000, 10 ** 9, ">=16k"))
WORDS = ("Wait", "But", "Alternatively", "Hmm", "However", "Maybe", "Let me check", "Let me verify", "Another")
DEPTH_NAMES = [f"{a // 1000}-{b // 1000}k" for a, b in zip(DEPTHS, DEPTHS[1:])] + [f">{DEPTHS[-1] // 1000}k"]


def stored(ids_wanted, max_length):
    """Stored base replies of those calibration questions that ended their thinking."""
    out = []
    for line in CAL.open(encoding="utf-8"):
        r = json.loads(line)
        if r["question_id"] in ids_wanted and r["closed"] and r["finished"] and len(r["token_ids"]) <= max_length:
            out.append(r)
    return out


def stratified(rows, count, seed):
    """`count` replies, the four length groups as equal as the stock allows, at most one per question if possible."""
    rng, groups = random.Random(seed), collections.defaultdict(list)
    for r in rows:
        groups[next(n for a, b, n in LENGTHS if a <= r["thinking_tokens"] < b)].append(r)
    for g in groups.values():
        rng.shuffle(g)
        seen = collections.Counter()
        order = []
        for r in g:
            order.append((seen[r["question_id"]], len(order), r))
            seen[r["question_id"]] += 1
        g[:] = [r for *_, r in sorted(order, key=lambda t: t[:2])]
    chosen, k = [], 0
    while len(chosen) < count and any(len(g) > k for g in groups.values()):
        chosen += [g[k] for _, g in sorted(groups.items()) if len(g) > k]
        k += 1
    return chosen[:count]


def own_replies(folder, max_length, keep_open=False):
    """The student's replies of one prompt_screen.py round on training questions, judged. With keep_open those that ended
    without closing their thinking count as wrong ones; otherwise they are left out."""
    assert (folder / "gen/.judged").exists(), "the programs of this round are not judged yet"
    asked = [json.loads(line) for line in (folder / "arms.jsonl").open(encoding="utf-8")]
    training, out = set(json.loads(SPLIT.read_text())["training"]), []
    for line in (folder / "gen/rollouts.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        part, question = asked[r["question_id"]]["qid"].split(":")
        assert part == "trn" and int(question) in training
        if (r["closed"] or keep_open) and r["finished"] and len(r["token_ids"]) <= max_length:
            out.append({**r, "question_id": int(question), "correct": r["correct"] and r["closed"]})
    return out


def gated(rows, arguments):
    """Batches in which `wrong_share` of the replies are wrong ones (repeated if there are too few) with their own a."""
    n_wrong = round(arguments.batch * arguments.wrong_share)
    n_right, rng = arguments.batch - n_wrong, random.Random(arguments.seed)
    wrong = [{**r, "a": arguments.wrong_a} for r in rows if not r["correct"]]
    own_a = {k: float(v) for k, v in (pair.split("=") for pair in arguments.a_by.split(",") if pair)}
    right = [{**r, "a": own_a.get(r["domain"], arguments.a)} for r in rows if r["correct"]]
    right = stratified(right, arguments.steps * n_right, arguments.seed)
    rng.shuffle(right)
    rng.shuffle(wrong)
    print(f"{len(wrong)} wrong replies, used {arguments.steps * n_wrong / max(1, len(wrong)):.1f} times each; right ones "
          f"(domain, a): {dict(collections.Counter((r['domain'], r['a']) for r in right))}", flush=True)
    return [r for k in range(len(right) // n_right) for r in
            right[k * n_right:(k + 1) * n_right] + [wrong[(k * n_wrong + j) % len(wrong)] for j in range(n_wrong)]]


class Traces:
    def __init__(self, tokenizer, device):
        self.tokenizer, self.device = tokenizer, device
        self.close_id = chat.think_ids(tokenizer)[1]
        self.end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")

    def reply(self, r):
        ids = list(r["token_ids"])
        return ids if ids[-1] == self.end_id else ids + [self.end_id]

    def prompt(self, r, arm=None):
        return chat.prompt_ids(self.tokenizer, with_instruction(r["prompt"], arm) if arm else r["prompt"])

    def states(self, model, prompt, reply):
        """Hidden state that predicts each token of the reply."""
        ids = torch.tensor([prompt + reply], device=self.device)
        base, hidden = hidden_states(model, ids)
        return base, hidden[len(prompt) - 1:-1]


def depth_index(n, device):
    return torch.bucketize(torch.arange(n, device=device), torch.tensor(DEPTHS[1:], device=device), right=True)


def bias_of(arm, size, device):
    """The logit bias of an arm's penalty as a vector over the vocabulary, or 0."""
    penalty = parts_of(arm)[1]
    if not penalty:
        return 0.0
    bias = torch.zeros(size, device=device)
    bias[list(OPENERS.values())] = -PENALTIES[penalty]
    return bias


def target(log_0, log_c, a, close_id, thinking, close="base", bias=0.0, cap=math.inf):
    """The log-probabilities the student is trained towards; `thinking` marks positions up to and with </think>.
    close: whose probability of </think> is kept, "base", "prompt" or "free" (it follows a like any other token).
    cap: beyond the prompted model itself (a > 1) no token is raised by more than a factor exp(cap)."""
    shift = log_c - log_0
    log_t = log_0 + a * shift if a <= 1 else log_c + (a - 1) * shift.clamp(max=cap)
    log_t = F.log_softmax(log_t + bias, dim=-1)
    if close != "free":
        keep = (log_0 if close == "base" else log_c)[:, close_id]       # log P(</think>)
        rest = torch.log1p(-keep.exp().clamp(max=1 - 1e-6))             # log of what is left for the others
        left = torch.log1p(-log_t[:, close_id].exp().clamp(max=1 - 1e-6))
        log_t = log_t + (rest - left)[:, None]
        log_t[:, close_id] = keep
    return torch.where(thinking[:, None], log_t, log_0)


def stop_kl(log_0, log_p):
    """KL between two stop decisions, given log P(</think>) under the target and under the student."""
    q0, q = (x.exp().clamp(max=1 - 1e-6) for x in (log_0, log_p))
    return q0 * (log_0 - log_p) + (1 - q0) * (torch.log1p(-q0) - torch.log1p(-q))


def distil_loss(model, traces, r, arm, a, keep_close, weights, scale, stop_weight=0.0, cap=math.inf):
    """Adds the gradient of the weighted KL(target || student) of one reply. weights[d] is the weight of one position in
    depth bin d. Returns the KL sums per bin before (target || base) and now (target || student), the counts, and the
    KL of the stop decision summed over the thinking."""
    reply, close = traces.reply(r), r["thinking_tokens"] - 1
    with torch.no_grad(), model.disable_adapter():
        base, reference = traces.states(model, traces.prompt(r), reply)
        prompt = parts_of(arm)[0]
        taught = traces.states(model, traces.prompt(r, prompt), reply)[1] if prompt else reference
    bias = bias_of(arm, base.config.vocab_size, reference.device)
    base, states = traces.states(model, traces.prompt(r), reply)
    n = states.shape[0]
    depth = depth_index(n, states.device)
    thinking = torch.arange(n, device=states.device) <= close
    per_position = torch.where(thinking, weights[depth], weights[-1])   # weights[-1]: the answer
    sums, stops = torch.zeros(2, len(DEPTHS) + 1, device=states.device), torch.zeros(1, device=states.device)
    group = torch.where(thinking, depth, torch.full_like(depth, len(DEPTHS)))

    def part(logits, start):
        s = slice(start, start + LOSS_CHUNK)
        log_p = F.log_softmax(logits, dim=-1)
        with torch.no_grad():
            log_0 = F.log_softmax(base.lm_head(reference[s]).float(), dim=-1)
            log_c = F.log_softmax(base.lm_head(taught[s]).float(), dim=-1)
            log_t = target(log_0, log_c, a, traces.close_id, thinking[s], keep_close, bias, cap)
            prob = log_t.exp()
            sums[0].index_add_(0, group[s], (prob * (log_t - log_0)).sum(-1))
        kl = (prob * (log_t - log_p)).sum(-1)
        sums[1].index_add_(0, group[s], kl.detach())
        stop = (stop_kl(log_t[:, traces.close_id], log_p[:, traces.close_id]) * thinking[s]).sum()
        stops.add_(stop.detach())
        return (kl * per_position[s]).sum() + stop_weight * stop

    loss = head_backward(base, states, part, scale)
    return loss, sums, torch.bincount(group, minlength=len(DEPTHS) + 1).float(), stops.item()


def sampled_close(log_p, close_id):
    """Probability of </think> after the sampler's top-k and top-p."""
    top, index = log_p.topk(SAMPLING["top_k"], dim=-1)
    p = top.exp()
    p = p / p.sum(-1, keepdim=True)
    p = p * ((p.cumsum(-1) - p) < SAMPLING["top_p"])
    p = p / p.sum(-1, keepdim=True)
    return (p * (index == close_id)).sum(-1)


def expected_length(hazard):
    """Expected number of thinking tokens if the reply is as written and ends at each token with that probability."""
    alive = torch.cumsum(torch.log1p(-hazard.double().clamp(max=1 - 1e-9)), 0)
    return 1.0 + alive[:-1].exp().sum().item()


@torch.no_grad()
def score_reply(model, traces, r, variants, paragraph, opener):
    """{variant: per-reply sums}. A variant is ("arm", name) or ("adapter", name); p0 is always the reference."""
    reply = traces.reply(r)[:r["thinking_tokens"]]
    adapters = hasattr(model, "disable_adapter")

    def run(kind, name):
        prompt = traces.prompt(r, parts_of(name)[0] if kind == "arm" and name else None)
        if kind == "adapter":
            model.set_adapter(name)
            return traces.states(model, prompt, reply)
        if adapters:
            with model.disable_adapter():
                return traces.states(model, prompt, reply)
        return traces.states(model, prompt, reply)

    base, reference = run("arm", None)
    n = len(reply)
    depth = depth_index(n, traces.device)
    starts = torch.zeros(n, dtype=torch.bool, device=traces.device)
    starts[1:] = paragraph[torch.tensor(reply[:-1], device=traces.device)]
    out = {}
    for kind, name in variants:
        _, states = run(kind, name)
        bias = bias_of(name, base.config.vocab_size, traces.device) if kind == "arm" else 0.0
        sums = torch.zeros(5, len(DEPTHS), device=traces.device)
        hazards = [[], []]
        for start in range(0, n, LOSS_CHUNK):
            s = slice(start, start + LOSS_CHUNK)
            log_0 = F.log_softmax(base.lm_head(reference[s]).float(), dim=-1)
            log_v = F.log_softmax(base.lm_head(states[s]).float() + bias, dim=-1)
            p_v, d = log_v.exp(), depth[s]
            kl = (p_v * (log_v - log_0)).sum(-1)
            q0, qv = (x[:, traces.close_id].exp().clamp(1e-12, 1 - 1e-6) for x in (log_0, log_v))
            close = qv * (qv / q0).log() + (1 - qv) * ((1 - qv) / (1 - q0)).log()   # KL of the stop decision alone
            st = starts[s].float()
            word_0, word_v = log_0.exp() @ opener, p_v @ opener
            for row, value in enumerate((torch.ones_like(kl), kl, close, st, (word_v - word_0) * st)):
                sums[row].index_add_(0, d, value)
            hazards[0].append(sampled_close(log_0, traces.close_id))
            hazards[1].append(sampled_close(log_v, traces.close_id))
        lengths = [expected_length(torch.cat(h)) for h in hazards]
        out[name] = {"sums": sums.tolist(), "expected": lengths}
    return out


def score(arguments):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    traces = Traces(tokenizer, arguments.device)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(arguments.device).eval()
    variants = [("arm", a) for a in arguments.arms.split(",") if a]
    for k, path in enumerate(p for p in arguments.adapters.split(",") if p):
        from peft import PeftModel
        if k == 0:
            model = PeftModel.from_pretrained(model, path, adapter_name=path.replace("/", "_").replace(".", "_"))
        else:
            model.load_adapter(path, adapter_name=path.replace("/", "_").replace(".", "_"))
        variants.append(("adapter", path.replace("/", "_").replace(".", "_")))
    model.eval()
    vocabulary = [tokenizer.decode([i]) for i in range(model.config.vocab_size)]
    paragraph = torch.tensor([t.endswith("\n\n") for t in vocabulary], device=arguments.device)
    first = {tokenizer.encode(w, add_special_tokens=False)[0] for w in WORDS if not w.startswith("Let")}
    opener = torch.zeros(model.config.vocab_size, device=arguments.device)
    opener[list(first)] = 1.0
    split = json.loads(SPLIT.read_text())
    rows = stratified(stored(set(split["selection"]), arguments.max_length), arguments.count, 0)
    print(f"{len(rows)} held-out replies, {sum(r['thinking_tokens'] for r in rows) / 1e6:.2f}M thinking tokens, "
          f"{len(variants)} variants", flush=True)
    records = []
    for k, r in enumerate(rows):
        records.append({"question_id": r["question_id"], "sample": r["sample"], "thinking_tokens": r["thinking_tokens"],
                        "scores": score_reply(model, traces, r, variants, paragraph, opener)})
        if k % 10 == 9:
            print(f"{k + 1}/{len(rows)}", flush=True)
    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    arguments.out.write_text(json.dumps(records))
    print(summary(records))


def summary(records):
    lines = ["variant            |" + "".join(f"{'kl ' + d:>11s}" for d in DEPTH_NAMES) + " | close share | words "
             + "".join(f"{d:>7s}" for d in DEPTH_NAMES) + " | stop ratio " + "".join(f"{n:>7s}" for *_, n in LENGTHS)]
    for name in records[0]["scores"]:
        s = sum(torch.tensor(r["scores"][name]["sums"]) for r in records)
        kl = s[1] / s[0].clamp(min=1)
        words = 100 * s[4] / s[3].clamp(min=1)
        ratios = []
        for a, b, _ in LENGTHS:
            group = [r["scores"][name]["expected"] for r in records if a <= r["thinking_tokens"] < b]
            ratios.append(sum(v for _, v in group) / max(1e-9, sum(v for v, _ in group)))
        lines.append(f"{name[-18:]:18s} |" + "".join(f"{v:11.4f}" for v in kl.tolist())
                     + f" | {100 * (s[2].sum() / s[1].sum().clamp(min=1e-9)).item():10.1f}% |       "
                     + "".join(f"{v:+7.1f}" for v in words.tolist()) + " |            "
                     + "".join(f"{v:7.2f}" for v in ratios))
    return "\n".join(lines)


def train(arguments):
    from transformers import AutoTokenizer
    torch.manual_seed(arguments.seed)
    traces = Traces(AutoTokenizer.from_pretrained(MODEL), arguments.device)
    model = trained_model(arguments.device, arguments.start or None)
    split = json.loads(SPLIT.read_text())
    if arguments.replies:
        first, *more = (own_replies(Path(name), arguments.max_length, arguments.stop_weight > 0)
                        for name in arguments.replies.split(","))
        rows = gated(first + [r for rows in more for r in rows if not r["correct"]], arguments)
    else:
        rows = [r for r in stored(set(split["training"]), arguments.max_length) if r["thinking_tokens"] < arguments.max_thinking]
        rows = stratified(rows, arguments.steps * arguments.batch, arguments.seed)
        rng = random.Random(arguments.seed)
        # each step holds the same mix of lengths: replies come in groups of four lengths, whole groups are shuffled
        groups = [rows[k:k + 4] for k in range(0, len(rows), 4)]
        rng.shuffle(groups)
        rows = [r for g in groups for r in g]
    steps = len(rows) // arguments.batch
    print(f"{len(rows)} replies, {sum(len(r['token_ids']) for r in rows) / 1e6:.2f}M tokens, {steps} steps, "
          f"arm {arguments.arm}, a {arguments.a}, close {arguments.close}, cap {arguments.cap}", flush=True)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=arguments.lr, weight_decay=0.0)
    model.train()
    arguments.out.mkdir(parents=True, exist_ok=True)
    (arguments.out / "arguments.json").write_text(json.dumps({k: str(v) for k, v in vars(arguments).items()}, indent=1))
    log = (arguments.out / "log.jsonl").open("a")
    started, seen = time.monotonic(), 0
    for step in range(steps):
        group = rows[step * arguments.batch:(step + 1) * arguments.batch]
        each = []
        for r in group:
            think = depth_index(r["thinking_tokens"], "cpu")
            each.append(torch.cat([torch.bincount(think, minlength=len(DEPTHS)).float(),
                                   torch.tensor([float(len(traces.reply(r)) - r["thinking_tokens"])])]))
        each = torch.stack(each)
        counts = each.sum(0)
        present = int((counts[:-1] > 0).sum())
        weights = torch.where(counts > 0, 1.0 / (counts.clamp(min=1) * present), torch.zeros_like(counts))
        weights = weights.expand_as(each).clone()
        if arguments.replies:                                       # 200: a few leftover tokens must not count as a reply
            weights = torch.where(each > 0, 1.0 / (each.clamp(min=200) * (each > 0).sum(0).clamp(min=1) * present), 0.0)
        weights[:, -1] *= present * arguments.answer_weight         # the answer as a whole counts answer_weight
        weights = weights.to(arguments.device)
        lr = arguments.lr * min(1.0, (step + 1) / arguments.warmup)
        for g in optimizer.param_groups:
            g["lr"] = lr
        total, sums, tokens, gate, stops = 0.0, 0, 0, torch.zeros(2), []
        for r, w in zip(group, weights):
            loss, s, n, stop = distil_loss(model, traces, r, arguments.arm if r.get("a", 1) else "", r.get("a", arguments.a),
                                           arguments.close, w, 1.0, arguments.stop_weight / len(group), arguments.cap)
            total += loss
            stops.append(stop)
            if r.get("a", 1):
                sums, tokens = sums + s, tokens + n
            else:                                                   # a wrong reply: distance from the base model
                gate += torch.stack([s[1].sum(), n.sum()]).cpu()
            seen += len(r["token_ids"])
        norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0).item()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        before, now = (sums / tokens.clamp(min=1)).tolist()
        row = {"step": step + 1, "loss": total, "norm": norm, "lr": lr, "target_kl": before, "kl": now,
               "kl_wrong": (gate[0] / gate[1].clamp(min=1)).item(), "stop": stops}
        log.write(json.dumps(row) + "\n")
        log.flush()
        minutes = (time.monotonic() - started) / 60
        learned = [1 - b / a if a > 0 else math.nan for a, b in zip(before, now)]
        print(f"step {step + 1}/{steps} loss {total:.4f} norm {norm:.3f} | target kl "
              + " ".join(f"{v:.4f}" for v in before) + " | learned " + " ".join(f"{100 * v:.0f}%" for v in learned)
              + (f" | wrong replies: kl to base {row['kl_wrong']:.4f}" if arguments.replies else "")
              + f" | stop kl per reply {sum(stops) / len(stops):.3f}, most {max(stops):.3f} | {minutes:.0f} min, ~{minutes / (step + 1) * (steps - step - 1):.0f} left, "
              f"{seen / max(1e-9, 60 * minutes):.0f} tokens/s", flush=True)
        if (step + 1) % arguments.save_every == 0 or step + 1 == steps:
            model.save_pretrained(arguments.out / f"step{step + 1}", safe_serialization=True)
    print("all completed", flush=True)


def scale(arguments):
    for by in arguments.by.split(","):
        out = arguments.adapter.with_name(f"{arguments.adapter.name}x{by}")
        shutil.copytree(arguments.adapter, out)
        config = json.loads((out / "adapter_config.json").read_text())
        alpha = config["lora_alpha"] * float(by)
        config["lora_alpha"] = int(alpha) if alpha == int(alpha) else alpha
        assert not config.get("use_rslora")
        (out / "adapter_config.json").write_text(json.dumps(config, indent=2))
        print(out, "lora_alpha", config["lora_alpha"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("score")
    p.add_argument("--arms", default="")
    p.add_argument("--adapters", default="", help="comma-separated adapter folders")
    p.add_argument("--count", type=int, default=64)
    p.add_argument("--max-length", type=int, default=32000)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p = commands.add_parser("train")
    p.add_argument("--arm", required=True)
    p.add_argument("--a", type=float, default=1.0)
    p.add_argument("--close", choices=("base", "prompt", "free"), default="base",
                   help="whose probability of </think> the target keeps")
    p.add_argument("--cap", type=float, default=math.inf, help="most a token is raised beyond the prompted model, nats")
    p.add_argument("--start", default="", help="continue from this adapter")
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--answer-weight", type=float, default=0.2)
    p.add_argument("--max-length", type=int, default=32000)
    p.add_argument("--max-thinking", type=int, default=10 ** 9, help="only replies with less thinking (stage 1b: 8000)")
    p.add_argument("--replies", default="", help="train on the student's own replies of this prompt_screen.py round")
    p.add_argument("--stop-weight", type=float, default=0.0, help="weight of the stop decision of a reply")
    p.add_argument("--a-by", default="", help="with --replies: a per domain for right replies, e.g. code=2,math=1")
    p.add_argument("--wrong-share", type=float, default=0.25, help="with --replies: share of wrong replies in a batch")
    p.add_argument("--wrong-a", type=float, default=0.0, help="with --replies: a for wrong replies")
    p.add_argument("--save-every", type=int, default=25)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p = commands.add_parser("scale")
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--by", required=True, help="comma-separated factors")
    arguments = parser.parse_args()
    {"score": score, "train": train, "scale": scale}[arguments.command](arguments)


if __name__ == "__main__":
    main()
