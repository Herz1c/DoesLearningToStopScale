"""Tests of the study's code without a card and without the model's weights (a few minutes on a processor: run it on the GPU machine, not on a laptop).

    python stopping/settle_test.py

Uses the real tokenizer, a tiny random model for training and scoring, and a stand-in for the vLLM engine that writes
made-up reasoning. The last test runs every job of chains/settle.py in order, in a temporary folder, down to both
verdicts. What it cannot show: vLLM itself, the speed, the memory, the sandbox's isolation. For those there is the
smoke run (SMOKE=1 python chains/settle.py all --cards 0).
"""

import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import tempfile
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
WORK = Path(tempfile.mkdtemp(prefix="settle_test_"))
TOKENIZER = os.environ.get("TOKENIZER", "Qwen/Qwen3-4B")
os.environ.update(SMOKE="1", BASE_MODEL=str(WORK / "tiny"), SETTLE_DEVICE="cpu", SETTLE_ROOT=str(WORK / "runs"),
                  SETTLE_CKPT=str(WORK / "checkpoints"), CAL=str(WORK / "none"), HF_HUB_DISABLE_PROGRESS_BARS="1")


def make_tiny():
    import torch
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(Qwen3Config(vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=2, head_dim=16,
                                         num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=40960))
    model.to(torch.bfloat16).save_pretrained(WORK / "tiny")
    AutoTokenizer.from_pretrained(TOKENIZER).save_pretrained(WORK / "tiny")


make_tiny()
from chains import settle as chain  # noqa: E402
from evaluation import chat  # noqa: E402
from stopping import code_tasks, settle_cap, settle_common as c, settle_generate, settle_grade, settle_labels  # noqa: E402
from stopping import settle_lists, settle_report, settle_score, settle_train  # noqa: E402

TOK = c.tokenizer_of()
CLOSE = chat.think_ids(TOK)[1]
enc = lambda text: TOK.encode(text, add_special_tokens=False)  # noqa: E731


# ---- the parts -----------------------------------------------------------------------------------------------

def test_boundaries():
    filler = "We add the numbers and look at what is left over in each of the cases here"
    text = f"<think>\n{filler}.\n\n{filler}. Wait, {filler}. But the sum\n\n{filler}. Butter is not a cue. Let me see. {filler}.\nHmm, {filler}. Alternatively, no."
    ids = enc(text)
    row = {"token_ids": ids + [CLOSE], "closed": True, "thinking_tokens": len(ids) + 1}
    found = [TOK.decode(ids[:cut]) for cut in c.places(TOK, ids, len(ids))]
    ends = [(f[-12:], text[len(f):][:14].strip()) for f in found]
    assert [e[1].split()[0].strip(",") for e in ends] == ["We", "Wait", "But", "We", "Let", "Hmm", "Alternatively"], ends
    assert all(text.startswith(f) for f in found)
    kept = c.boundaries(TOK, row, 40)
    assert kept[0] >= 32 and all(b - a >= 16 for a, b in zip(kept, kept[1:])) and kept[-1] < c.thinking_end(row)
    many = enc("<think>\n" + (filler + ".\n\n") * 200)
    assert len(c.boundaries(TOK, {"token_ids": many, "closed": False, "thinking_tokens": len(many)}, 40)) == 40


def test_closing():
    for text, single in (("so x is 4.\n\n", "so x is 4.\n"), ("so x is 4.", "so x is 4.\n"), ("so x is 4\n", "so x is 4\n"), ("a\n\n\n", "a\n")):
        ids = enc(text)
        assert TOK.decode(c.before_close(TOK, ids, "newline")) == single, text
        assert c.before_close(TOK, ids, "as_is") == ids
        whole = c.closing(TOK, ids, "newline", c.HEADER["math_boxed"])
        assert TOK.decode(whole) == single + "</think>\n\n**Final Answer**\n\\boxed{" and whole.count(CLOSE) == 1
    # the natural form of the last token is reproduced, not just its text
    assert c.before_close(TOK, enc("so x is 4.\n\n"), "newline") == enc("so x is 4.\n")


def test_answers():
    assert c.answer_of("math_boxed", "\\frac{1}{2}} and") == "\\frac{1}{2}"
    assert c.answer_of("math_boxed", "12345678 +") == "12345678 +"
    assert c.answer_of("multiple_choice", " **B**. because") == "B" and c.answer_of("multiple_choice", "") == ""
    assert c.same_answer("math_boxed", "\\frac{1}{2}", "0.5") and not c.same_answer("math_boxed", "3", "4")
    assert not c.same_answer("math_boxed", "", "") and not c.same_answer("code_io", "0110", "0111")
    assert c.agreement("multiple_choice", ["A", "B", "A", "B", "B"], "B") == [0, 0, 0, 1, 1]
    assert c.agreement("multiple_choice", ["C", "C"], "C") == [1, 1], "a stable wrong answer is still 'stop'"
    assert settle_labels.own_answer("math_boxed", "<think>\\boxed{1}</think>\n\nSo \\boxed{\\frac{3}{4}}.") == "\\frac{3}{4}"
    assert settle_labels.own_answer("multiple_choice", "</think>\n\nText\nFinal answer: C") == "C"
    assert settle_labels.choose_form({"as_is": [1] * 81 + [0] * 19, "newline": [1] * 80 + [0] * 20})[0] == "newline"
    assert settle_labels.choose_form({"as_is": [1] * 83 + [0] * 17, "newline": [1] * 80 + [0] * 20})[0] == "as_is"


def test_files():
    path = WORK / "f.jsonl"
    path.write_text('{"id": 1, "sample": 0}\n{"id": 2, "sam', encoding="utf-8")
    assert len(c.read_rows(path)) == 1
    with c.appender(path) as stream:
        stream.write('{"id": 3, "sample": 0}\n')
    assert [r["id"] for r in c.read_rows(path)] == [1, 3]
    try:
        c.keyed([{"id": 1, "sample": 0}] * 2)
    except ValueError:
        return
    raise AssertionError("a doubled reply went unnoticed")


def test_loss():
    """The chunked loss and gradient against the formula written out on whole tensors."""
    import torch
    import torch.nn.functional as F
    torch.manual_seed(1)
    model = settle_train.new_model(c.MODEL, "cpu").float()
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_B" in n:
                p.normal_(0, 0.02)
    ids, start, cuts, y = torch.randint(0, 5000, (1, 700)), 20, [40, 90, 300, 610], [0, 1, 0, 1]
    chunk, settle_train.LOSS_CHUNK = settle_train.LOSS_CHUNK, 512
    loss, seen = settle_train.settle_loss(model, ids, start, cuts, y, CLOSE, 1 / 8)
    mine = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad()
    with torch.no_grad(), model.disable_adapter():
        log_q = F.log_softmax(model(ids).logits[0].float(), -1)
    log_p = F.log_softmax(model(ids).logits[0].float(), -1)
    total = 0.0
    for j in range(700 - start):
        row = start - 1 + j
        p = log_p[row, CLOSE]
        if j in cuts:
            total = total - (0.10 * p if y[cuts.index(j)] else torch.log(1 - p.exp()))
        else:
            total = total + 0.20 * (log_q[row].exp() * (log_q[row] - log_p[row])).sum()
    (total / 8).backward()
    assert math.isclose(loss, total.item(), rel_tol=1e-3), (loss, total.item())
    assert seen["stops"] == 2 and seen["goes"] == 2 and seen["others"] == 676
    for n, p in model.named_parameters():
        if n in mine:
            assert torch.allclose(mine[n], p.grad, atol=2e-5, rtol=2e-2), n
    settle_train.LOSS_CHUNK = chunk
    assert torch.isfinite(settle_train.log_not(torch.tensor([0.0, -1e-9]))).all()
    rates = [settle_train.rate(s, 375) for s in (0, 36, 37, 374)]
    assert math.isclose(rates[0], 3e-4 / 37, rel_tol=1e-6) and max(rates) <= 3e-4 and 0 < rates[3] < 1e-6


def toy_rows(count=20):
    rng = random.Random(0)
    return [{"ids": [rng.randrange(5000) for _ in range(120)], "prompt_length": 10, "key": [str(k), 0], "cuts": [30, 60, 90], "y": [0, 1, 1]} for k in range(count)]


def test_restart():
    """Stopped after two updates and started again = never stopped."""
    import torch
    weights = lambda m: torch.cat([p.detach().float().flatten() for p in m.parameters() if p.requires_grad])  # noqa: E731
    rows = toy_rows()
    whole = weights(settle_train.train(rows, WORK / "a", 0, 2, CLOSE))
    settle_train.train(rows, WORK / "b", 0, 2, CLOSE, stop_after=2)
    again = weights(settle_train.train(rows, WORK / "b", 0, 2, CLOSE))
    assert torch.allclose(whole, again, atol=1e-6), float((whole - again).abs().max())
    assert not torch.allclose(whole, weights(settle_train.train(rows, WORK / "d", 1, 2, CLOSE)), atol=1e-6)


def test_learns():
    """The loss raises p(</think>) at stop places and not at the others."""
    import torch
    rows, old = toy_rows(16), settle_train.LR
    settle_train.LR = 1e-2
    model = settle_train.train(rows, WORK / "l", 0, 12, CLOSE)
    settle_train.LR = old
    seen = {0: [], 1: []}
    with torch.no_grad():
        for r in rows:
            log_p = torch.log_softmax(model(torch.tensor([r["ids"]])).logits[0].float(), -1)[:, CLOSE]
            for cut, y in zip(r["cuts"], r["y"]):
                seen[y].append(log_p[r["prompt_length"] + cut - 1].item())
    stop, go = (sum(seen[k]) / len(seen[k]) for k in (1, 0))
    start = -math.log(151936)        # the random model starts even; it is tiny and the stop weight small, so the step is too
    assert stop > go + 0.2 and stop > start + 0.3, (stop, go, start)


def test_scores():
    """Scores along one pass equal the ones of separate passes over each prefix."""
    import torch
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(c.MODEL, dtype=torch.float32).eval()
    ids = torch.randint(0, 5000, (1, 200))
    got = settle_score.scores(model, ids, [50, 120, 190], CLOSE)
    for place, value in zip([50, 120, 190], got):
        with torch.no_grad():
            alone = torch.log_softmax(model(ids[:, :place]).logits[0, -1].float(), -1)[CLOSE].item()
        assert abs(alone - value) < 1e-3


def test_screening():
    """With made-up yields the rounds fill the list, and the list does not depend on the size of the rounds."""
    old = c.PLAN.copy()
    c.PLAN.update({"short": 2000, "long": 8000, "cap_train": 8192,
                   "test": {"<2k": {"math": 20, "code": 20, "choice": 20}, "2-8k": {"math": 20, "code": 20, "choice": 20}, "8-32k": {"math": 48, "code": 48, "choice": 24}},
                   "rep": {"questions": 50, "first": 6, "rollouts": 20, "low": 0.25, "high": 0.75, "round": 100}})
    rng = random.Random(3)
    rows = [{"id": f"{d}{k}", "domain": d} for k in range(500) for d in c.DOMAINS]
    def truth(d):
        long = rng.random() < {"math": 0.3, "code": 0.35, "choice": 0.01}[d]
        return [{"thinking_tokens": rng.randint(9000, 30000) if long else rng.randint(300, 7500), "correct": rng.random() < 0.6} for _ in range(2)]
    answers = {r["id"]: truth(r["domain"]) for r in rows}
    table, asked = {}, []
    for _ in range(4):
        now = settle_lists.next_round("test", rows, table)
        asked.append(len(now))
        table.update({r["id"]: answers[r["id"]] for r in now})
    got, want, _, fits = settle_lists.fill("test", rows, table)
    everything = settle_lists.fill("test", rows, answers)[0]
    assert [r["id"] for r in got] == [r["id"] for r in everything], asked
    long = [r for r in got if r["bucket"] == "8-32k"]
    assert len(long) == 120 and sum(want["8-32k"].values()) == 120 and asked[-1] == 0, (len(long), asked)
    # the replication: only questions with 20 replies, a quarter to three quarters of them right
    chance = {f"m{k}": rng.random() for k in range(800)}
    rows, table, spent = [{"id": q, "domain": "math"} for q in chance], {}, 0
    for _ in range(4):
        for r in settle_lists.next_round("rep", rows, table):
            table.setdefault(r["id"], []).extend({"correct": rng.random() < chance[r["id"]]} for _ in range(r["want"][1]))
            spent += r["want"][1]
    good = [q for q, t in table.items() if settle_lists.middle(t)]
    assert len(good) >= 50 and all(5 <= sum(x["correct"] for x in table[q]) <= 15 for q in good), len(good)
    print(f"    screening: rounds of {asked}; replication {spent} replies for {len(good)} questions")
    c.PLAN.clear()
    c.PLAN.update(old)


def test_budget():
    rows = [(t, t + 300, "g") for t in (500, 1500, 4000, 9000)]
    for target in (900.0, 2000.0, 3000.0):
        b = settle_cap.budget_for(rows, target, {"g": 200})
        assert settle_cap.mean_tokens(rows, b, {"g": 200}) <= target < settle_cap.mean_tokens(rows, b + 1, {"g": 200}) + 1e-9, (target, b)
    assert settle_cap.budget_for(rows, 10 ** 6, {"g": 200}) == 9000


def test_verdict():
    v = settle_report.verdict_of
    assert v((-6, -9, -3), 25, (5, 1, 9)) == "COLLAPSES" and v((-6, -13, 1), 25, (5, 1, 9)) == "UNDECIDED"
    assert v((-1, -4, 2), 20, (5, 1, 9)) == "HOLDS" and v((-1, -4, 2), 9, (5, 1, 9)) == "SAFE, NO GAIN"
    assert v((-1, -4, 2), 20, (5, -1, 9)) == "SAFE, NO GAIN" and v((-3, -6, 0), 30, (5, 1, 9)) == "UNDECIDED"
    rng = random.Random(0)
    base = [rng.random() for _ in range(120)]
    value, low, high = settle_report.interval(settle_report.points, [b - 0.1 for b in base], base)
    assert abs(value + 10) < 1e-6 and abs(low + 10) < 1e-6 and abs(high + 10) < 1e-6
    value, low, high = settle_report.interval(settle_report.saved, [70.0] * 50, [100.0] * 50)
    assert abs(value - 30) < 1e-9


def test_signal():
    near = c.PLAN["near"]
    assert settle_report.pair_share([(0, 9000, 1, 0.9), (1, 9100, 0, 0.1)]) == 1.0
    assert settle_report.pair_share([(0, 9000, 1, 0.9), (0, 9100, 0, 0.1)]) is None, "same chain"
    assert settle_report.pair_share([(0, 9000, 1, 0.9), (1, 9001 + near, 0, 0.1)]) is None, "too far apart"
    rng, clock = random.Random(1), []
    for sample in range(40):        # a score that only knows the time
        turn = rng.uniform(8200, 32000)
        clock += [(sample, d, int(d > turn), d) for d in range(8200 + rng.randrange(400), 32000, 400)]
    assert abs(settle_report.pair_share(clock) - 0.5) < 0.06


def test_plan():
    listed = chain.jobs()
    names = [j.name for j in listed]
    assert len(set(names)) == len(names)
    for stage in chain.STAGES:
        mine = [j for j in listed if j.stage == stage]
        one, two = chain.simulate(mine, 1), chain.simulate(mine, 2)
        assert two[0] <= one[0] and abs(one[1] - two[1]) < 1e-6
    for job in listed:
        assert (REPO / job.command[0]).exists(), job.command


# ---- the whole chain with a stand-in engine --------------------------------------------------------------------

class FakeStream:
    """Writes reasoning with paragraph breaks and cues; the answer settles somewhere on the way."""

    def __init__(self, longest, max_seqs, model=None, revision=None, memory=0.9):
        self.longest, self.model, self.trained = longest, str(model or ""), "merged" in str(model or "")

    def run(self, jobs, done, label="", total=None):
        tokens, jobs = 0, list(jobs)
        random.Random(0).shuffle(jobs)          # replies finish in any order
        for key, ids, settings in jobs:
            assert len(ids) + settings["max_tokens"] <= self.longest + 64, (label, len(ids), settings["max_tokens"], self.longest)
            text = TOK.decode(ids)
            kind = "math" if "Put your final answer" in text else "choice" if "correct option" in text else "code"
            rng = random.Random(settings.get("seed", len(ids)))
            closed = CLOSE in ids
            if "seed" in settings and not closed:
                out = enc(self.think(rng, kind))
            elif "seed" in settings:
                out = enc(self.answer(kind, rng.random() < 0.8))
            else:
                known = rng.random() < 0.9
                out = enc({"math": "42}$" if known else f"{rng.randint(1, 5)}}}", "choice": " B" if known else " C",
                           "code": self.program(known)}[kind])
            finished = "stop"
            if "seed" in settings:
                out = out + enc("<|im_end|>")
            if len(out) > settings["max_tokens"]:
                out, finished = out[:settings["max_tokens"]], "length"
            tokens += len(out)
            done(key, SimpleNamespace(token_ids=out, text=TOK.decode(out, skip_special_tokens=True), finish_reason=finished))
        return tokens, 1.0

    def program(self, right):
        return f"print(int(input()) + {1 if right else 2})\n"

    def answer(self, kind, right):
        return {"math": f"So it is \\boxed{{{42 if right else 41}}}.", "choice": f"Because.\nFinal answer: {'B' if right else 'C'}",
                "code": f"Here:\n```python\n{self.program(right)}```"}[kind]

    def think(self, rng, kind):
        size = rng.choice((8, 25, 60, 110)) * (0.6 if self.trained else 1)
        parts = [rng.choice(("We look at the next case and add what is left", "Wait, the sum before was not quite right here",
                             "This gives the same value as in the first line")) + f" ({rng.randrange(1000)})" + rng.choice((".\n\n", ". But then ", ". "))
                 for _ in range(int(size * rng.uniform(0.7, 1.6)))]
        return "<think>\n" + "".join(parts) + "done.\n</think>\n\n" + self.answer(kind, rng.random() < 0.7)


def fake_questions(count, tag):
    from stopping.long_tasks import CHOICE_SUFFIX, CODE_PREFIX, MATH_SUFFIX, user
    rows = []
    for k in range(count):
        rows.append({"prompt": user(f"{tag} sum number {k}: what is 40 plus 2?" + MATH_SUFFIX), "answer": "42", "task": "math_boxed", "source": "t", "part": "dm_5"})
        rows.append({"prompt": user(CODE_PREFIX + f"{tag} task {k}: print x plus one."), "answer": "", "task": "code_io", "source": "t", "part": "cf_1",
                     "tests": [{"input": f"{x}\n", "output": f"{x + 1}\n"} for x in (1, 5)]})
        rows.append({"prompt": user(f"{tag} question {k}: which one?\n\nA. no\nB. yes{CHOICE_SUFFIX}"), "answer": "B", "task": "multiple_choice", "source": "t", "part": "medqa"})
    return rows


def run_job(job):
    module = {m.__name__.split(".")[-1]: m for m in (settle_cap, settle_generate, settle_grade, settle_labels, settle_lists, settle_report,
                                                     settle_score, settle_train)}[Path(job.command[0]).stem]
    before, sys.argv = sys.argv, job.command
    try:
        return module.main()
    finally:
        sys.argv = before


def test_whole_chain():
    here = os.getcwd()
    os.chdir(WORK)
    os.environ.setdefault("JUDGE_WORKERS", "4")
    c.write_rows("data/long_cal_all.jsonl", fake_questions(30, "old"))
    c.write_rows("data/long_full_all.jsonl", fake_questions(5, "full"))
    rows = [settle_lists.plain(r, settle_lists.TASKS[r["task"]]) for r in fake_questions(24, "new")]
    c.write_rows(c.ROOT / "test" / "candidates.jsonl", rows)
    c.write_rows(c.ROOT / "test2" / "candidates.jsonl", [settle_lists.plain(r, settle_lists.TASKS[r["task"]]) for r in fake_questions(24, "more")])
    from stopping.long_tasks import MATH_SUFFIX, user
    five = [{"prompt": user(f"Evaluate item {k} of another sheet." + MATH_SUFFIX), "answer": "42", "task": "math_boxed"} for k in range(16)]
    c.write_rows(c.ROOT / "math500.jsonl", [settle_lists.plain(r, "math") for r in five])
    c.write_rows(c.ROOT / "avoid_aime.jsonl", [{"question": "nothing like the others at all"}])
    c.Stream = FakeStream
    if os.name != "posix" or os.environ.get("NO_SANDBOX"):       # our own harmless programs only
        code_tasks.sandbox_command = lambda worker=None: [sys.executable, str(worker or code_tasks.WORKER)]
    c.CONFSFT = (c.MODEL, "")
    for job in chain.jobs():
        if job.name == "avoid":
            continue
        run_job(job)
        if job.name == "base_a":        # stopped halfway: the rest is made again, nothing twice
            path = c.ROOT / "test" / "base_a.jsonl"
            whole = c.keyed(c.read_rows(path))
            data = path.read_bytes()
            path.write_bytes(data[:len(data) * 2 // 3])
            assert len(c.read_rows(path)) < len(whole)
            run_job(job)
            again = c.keyed(c.read_rows(path))
            assert again == whole, "a restarted run gave other replies"
    screen = c.keyed(c.read_rows(c.ROOT / "test" / "replies.jsonl"))
    arm = c.keyed(c.read_rows(c.ROOT / "test" / "base_a.jsonl"))
    assert any(k in screen for k in arm) and all(screen[k]["token_ids"] != arm[k]["token_ids"] for k in arm if k in screen), "screening replies came back"
    used = {r["id"] for r in c.read_rows(c.ROOT / "lists" / "train.jsonl")}
    assert not used & {r["id"] for r in c.read_rows(c.ROOT / "lists" / "both.jsonl")}
    first, second = (json.loads((c.ROOT / f"{n}_look.json").read_text()) for n in ("first", "second"))
    assert first["verdict"] in ("COLLAPSES", "HOLDS", "SAFE, NO GAIN", "UNDECIDED") and first["8-32k"]["STATE"]["saving"][0] > 15
    budget = first["budget"]["8-32k"]
    assert abs(budget["cap_tokens"] / budget["state_tokens"] - 1) < 0.1, budget
    assert set(first["signal"]) >= {"base", "s0", "s1", "s2", "confsft", "STATE (mean of seeds)"} and "signal" in second
    os.chdir(here)


def main():
    chat.leave = lambda status=0: None
    failed = []
    wanted = sys.argv[1:]
    for name, test in [(n, t) for n, t in globals().items() if n.startswith("test_") and (not wanted or n in wanted)]:
        try:
            test()
            print(f"OK    {name}", flush=True)
        except Exception:       # noqa: BLE001 -- the others still run
            import traceback
            traceback.print_exc()
            print(f"FAIL  {name}", flush=True)
            failed.append(name)
    shutil.rmtree(WORK, ignore_errors=True)
    print("ALL OK" if not failed else f"FAILED: {', '.join(failed)}")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
