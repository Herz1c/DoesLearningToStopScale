"""Tests of the study's code without a card and without the model's weights (a few minutes on a processor: run it on the GPU machine, not on a laptop).

    python stopping/settle_test.py

Uses the real tokenizer, a tiny random model for training and scoring, and a stand-in for the vLLM engine that writes
made-up reasoning. The last test runs every job of chains/settle.py in order, in a temporary folder, down to both
verdicts. It shows that the pieces fit together and nothing more: the stand-in writes shorter replies for a trained model
because it is told to, so the "saving" there is no sign that training works. What no test here can show: vLLM itself, the
real models and sources, the speed, the memory, the sandbox's isolation, the scheduler. For those there is the smoke run
(SMOKE=1 python chains/settle.py all --cards 0).
"""

import collections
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
    model.lm_head.weight.data *= 20         # a model this small could otherwise hardly tell one token from another
    model.to(torch.bfloat16).save_pretrained(WORK / "tiny")
    pinned = "1cfa9a7208912126459214e8b04321603b3df60c" if TOKENIZER == "Qwen/Qwen3-4B" else None         # settle_common.MODEL_REVISION
    AutoTokenizer.from_pretrained(TOKENIZER, revision=pinned).save_pretrained(WORK / "tiny")


make_tiny()
from chains import settle as chain  # noqa: E402
from evaluation import chat, lcb_worker  # noqa: E402
from stopping import code_tasks, settle_judge, settle_cap, settle_common as c, settle_generate, settle_grade, settle_labels  # noqa: E402
from stopping import settle_lists, settle_report, settle_score, settle_train  # noqa: E402

SANDBOX = code_tasks.sandbox_command
TOK = c.tokenizer_of()
CLOSE = chat.think_ids(TOK)[1]
enc = lambda text: TOK.encode(text, add_special_tokens=False)  # noqa: E731


def refuses(what, *arguments, **named):
    """The call must end with an error meant for the reader (SystemExit) or a ValueError."""
    try:
        what(*arguments, **named)
    except (SystemExit, ValueError) as error:
        return str(error)
    raise AssertionError(f"{getattr(what, '__name__', what)} went through")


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
    assert c.agreement("code_io", ["0000", "0110", "0110"], "0110") == [0, 1, 1]
    assert c.agreement("code_io", ["0000", "0000"], "0000") == [0, 0], "two programs that pass nothing are not the same answer"
    short = lambda text, reason="stop": SimpleNamespace(text=text, finish_reason=reason)  # noqa: E731
    assert c.cut_off("math_boxed", short("12345678 +")) and not c.cut_off("math_boxed", short("\\frac{1}{2}} and"))
    assert c.cut_off("code_io", short("x", "length")) and not c.cut_off("code_io", short("x"))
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
    refuses(c.keyed, [{"id": 1, "sample": 0}] * 2)
    # a last line that is whole but has not ended: not read, and written again without a double
    path.write_text('{"id": 1, "sample": 0}\n{"id": 2, "sample": 0}', encoding="utf-8")
    assert [r["id"] for r in c.read_rows(path)] == [1]
    with c.appender(path) as stream:
        stream.write('{"id": 2, "sample": 0}\n')
    assert [r["id"] for r in c.read_rows(path)] == [1, 2]
    # a file made one way is not continued another way
    made = WORK / "made.jsonl"
    c.claim(made, model="a", cap=1)
    c.claim(made, model="a", cap=1)
    assert "model" in refuses(c.claim, made, model="b", cap=1)
    assert "missing" in refuses(c.claim, path, model="a")
    refuses(c.remove, WORK / "f.jsonl")         # outside the study's two folders
    assert path.exists()


def test_numbers():
    same = lcb_worker.same_output
    assert same("3 4\n", "3 4") and same("0.3333333", "0.33333333") and same("1e3", "1000")
    assert not same("nan", "5") and not same("inf", "1") and not same("inf", "nan")
    assert not same("100000000000000001", "100000000000000002"), "whole numbers are exact"
    big = 2 ** 53
    assert not same(f"{big + 1}.0", str(big)) and not same(f"{big + 1}.0", f"{big}.0") and same(f"{big + 1}.00", str(big + 1)) and same("1e20", str(10 ** 20))
    assert not same("1000001.0", "1000000") and not same("1000001.0", "1000000.0") and same("1000000.0", "1000000") and same("1000000.4", "1000000.5")
    from evaluation.reference import grade_math
    assert not grade_math("5", "\\boxed{.5}")[0] and grade_math("5", "\\boxed{5.}")[0] and grade_math("12345678901234567890", "\\boxed{12,345,678,901,234,567,890}")[0]


def test_judge():
    """A fault of the machine is never a wrong answer. The sandbox is played by a function."""
    j, before = settle_judge, settle_judge.run_shares
    items = [("good", "g", ["t"] * 3), ("bad", "b", ["t"] * 3), ("odd", "o", ["t"] * 3)]
    calls = []

    def play(odd_first, odd_alone, known):
        def run(shares, first_failure):
            calls.append([[k for k, *_ in s] for s in shares])
            found = {}
            for share in shares:
                for key, _, tests in share:
                    mark = {"good": "111", "bad": "10-", "odd": odd_alone if len(share) == 1 and len(shares) == 1 else odd_first}.get(key, known)
                    if mark is not None:
                        found[key] = mark
            return found
        return run
    try:
        j.run_shares = play(None, "111", "111")
        assert {k: v["status"] for k, v in j.judge(items, True, 2).items()} == {"good": "PASS", "bad": "WRONG", "odd": "PASS"}
        j.run_shares = play("J--", "0--", "111")
        assert j.judge(items, True, 2)["odd"]["status"] == "WRONG"
        j.run_shares = play("TTT", "111", "111")
        assert j.judge(items, True, 2, quiet=1)["odd"]["status"] == "PASS", "a time limit is tried again"
        j.run_shares = play("TTT", "TTT", "111")
        assert j.judge(items, True, 2, quiet=1)["odd"]["status"] == "TIMEOUT"
        calls.clear()
        j.run_shares = play("TTT", "TTT", "111")
        assert j.judge(items[2:], True, 1, quiet=1)["odd"]["status"] == "TIMEOUT" and len(calls) == 2, "tried again with a single worker too"
        j.run_shares = play("TTT", None, "111")
        assert j.judge(items, True, 2, quiet=1)["odd"]["status"] == "BREAKS", "the first run's time limit is no verdict"
        turns = iter(["TTT", "111"])        # the machine lost it, then a time limit: that is its first one
        j.run_shares = lambda shares, first: play(None, next(turns), "111")(shares, first) if len(shares) == 1 and len(shares[0]) == 1 else play(None, None, "111")(shares, first)
        assert j.judge(items, True, 2)["odd"]["status"] == "PASS"
        j.run_shares = play(None, None, "111")
        assert j.judge(items, True, 2)["odd"] == {"passes": "000", "status": "BREAKS"}, "known-right programs pass, so it is the program"
        j.run_shares = play(None, None, None)
        assert "Nothing was graded" in refuses(j.judge, items, True, 2)
        j.run_shares = play("111", "111", "000")
        refuses(j.require, 4)
    finally:
        j.run_shares = before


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
    # log(1 - p): the plain case, and a model so sure that p rounds to 1 - value and gradient must both survive
    plain = settle_train.log_not(torch.tensor([[0.2, 0.3, 0.5]]).log(), 0)
    assert math.isclose(plain.item(), math.log(0.8), rel_tol=1e-5)
    sure = torch.zeros(1, 1000)
    sure[0, 7] = 40.0
    sure.requires_grad_(True)
    value = settle_train.log_not(sure, 7)
    value.sum().backward()
    assert math.isclose(value.item(), math.log(999) - 40, rel_tol=1e-4) and abs(sure.grad[0, 7].item() + 1) < 1e-4, (value, sure.grad[0, 7])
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
    # a saved state goes on only with what it began with
    refuses(settle_train.train, rows, WORK / "b", 1, 2, CLOSE)
    refuses(settle_train.train, rows, WORK / "b", 0, 2, CLOSE, stop_weight=0.025)
    refuses(settle_train.train, [dict(rows[0], y=[1, 1, 1])] + rows[1:], WORK / "b", 0, 2, CLOSE)


def test_examples():
    """Training starts only with every chain and every label."""
    from stopping.long_tasks import user
    ids = enc("<think>\n" + "We add one more. " * 30)
    c.write_rows(WORK / "e.data", [{"id": q, "prompt": user("How many?")} for q in "ab"])
    chain_ = lambda q, s: {"id": q, "sample": s, "token_ids": ids + [CLOSE], "closed": True, "thinking_tokens": len(ids) + 1, "finished": True}  # noqa: E731
    mark = lambda q, s, **more: {"id": q, "sample": s, "end": len(ids), "cuts": [40, 80], "y": [0, 1], **more}  # noqa: E731
    keys = [(q, s) for q in "ab" for s in (0, 1)]
    get = lambda: settle_train.examples(WORK / "e.data", WORK / "e.replies", WORK / "e.labels", TOK, 1500, 2)  # noqa: E731
    c.write_rows(WORK / "e.replies", [chain_(*k) for k in keys])
    c.write_rows(WORK / "e.labels", [mark(*k) for k in keys])
    assert len(get()) == 4 and get()[0]["cuts"] == [40, 80]
    c.write_rows(WORK / "e.labels", [mark(*k) for k in keys[1:]])
    assert "1 labels are missing" in refuses(get)
    c.write_rows(WORK / "e.labels", [mark(*k) for k in keys[1:]] + [mark("a", 0, y=[1])])
    refuses(get)


def cue_rows(count, seed):
    """Chains whose boundaries lie at the same three places, half of them stop. Only the token before a boundary tells which:
    a model that learned where the stops are, and not what they look like, gains nothing."""
    rng, rows = random.Random(seed), []
    for k in range(count):
        ids, y = [rng.randrange(100, 5000) for _ in range(120)], [rng.randrange(2) for _ in range(3)]
        for cut, settled in zip((30, 60, 90), y):
            ids[10 + cut - 1] = 11 if settled else 12
        rows.append({"ids": ids, "prompt_length": 10, "key": [f"{seed}:{k}", 0], "cuts": [30, 60, 90], "y": y})
    return rows


def test_learns():
    """On chains it has not seen, the trained model raises p(</think>) where the content says stop, and less elsewhere, at the
    very same positions. Measured before and after."""
    import torch

    def look(model):
        seen = {0: [], 1: []}
        with torch.no_grad():
            for r in cue_rows(30, 2):
                log_p = torch.log_softmax(model(torch.tensor([r["ids"]])).logits[0].float(), -1)[:, CLOSE]
                for cut, y in zip(r["cuts"], r["y"]):
                    seen[y].append(log_p[r["prompt_length"] + cut - 1].item())
        return [sum(seen[k]) / len(seen[k]) for k in (1, 0)]
    old, settle_train.LR = settle_train.LR, 1e-2
    try:
        before = look(settle_train.new_model(c.MODEL, "cpu").eval())
        after = look(settle_train.train(cue_rows(48, 1), WORK / "l", 0, 12, CLOSE).eval())
    finally:
        settle_train.LR = old
    rise = [b - a for a, b in zip(before, after)]
    print(f"    log p(</think>) at stop {before[0]:.2f} -> {after[0]:.2f}, at go on {before[1]:.2f} -> {after[1]:.2f}")
    assert rise[0] > 1.0 and rise[0] - rise[1] > 1.0, "it did not learn, or it learned the place instead of the content"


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
    c.PLAN.update({"short": 2000, "long": 8192, "cap_train": 8192, "unsolved": 8,
                   "test": {"<2k": {"math": 20, "code": 20, "choice": 20}, "2-8k": {"math": 20, "code": 20, "choice": 20}, "8-32k": {"math": 48, "code": 48, "choice": 24}},
                   "rep": {"questions": 50, "first": 6, "rollouts": 20, "low": 0.25, "high": 0.75, "round": 100}})
    rng = random.Random(3)
    rows = [{"id": f"{d}{k}", "domain": d} for k in range(500) for d in c.DOMAINS]
    def truth(d):
        long = rng.random() < {"math": 0.3, "code": 0.35, "choice": 0.01}[d]
        return [{"thinking_tokens": rng.randint(9000, 30000) if long else rng.randint(300, 7500), "correct": rng.random() < 0.6} for _ in range(2)]
    answers = {r["id"]: truth(r["domain"]) for r in rows}
    table, asked = {}, []
    ends = {j.command[3]: c.DOMAINS if j.command[-1] == "--last" else j.command[5:] for j in chain.jobs() if j.name.startswith("test.round")}
    assert ends == {"1": [], "2": [], "3": [], "4": ["choice"], "5": [], "6": c.DOMAINS}
    for n in range(6):
        now = settle_lists.next_round("test", rows, table, ends[str(n + 1)])
        asked.append(len(now))
        table.update({r["id"]: answers[r["id"]] for r in now})
    got, want, _, fits = settle_lists.fill("test", rows, table)
    everything = settle_lists.fill("test", rows, answers)[0]
    judged = lambda rows_: [r["id"] for r in rows_ if r["bucket"] != "unsolved"]  # noqa: E731
    assert judged(got) == judged(everything), asked
    left = [r for r in got if r["bucket"] == "unsolved"]
    assert left and all(r["most"] == c.PLAN["unsolved_samples"] and not any(x["correct"] for x in answers[r["id"]]) for r in left)
    long = [r for r in got if r["bucket"] == "8-32k"]
    assert len(long) == 120 and sum(want["8-32k"].values()) == 120 and asked[-1] == 0, (len(long), asked)
    # multiple choice runs out in the fourth round with 22 of 24, when mathematics and code have exactly their 48: the two
    # places that move there still get a round, and not every candidate is screened for them
    hard, easy, short = ([{"thinking_tokens": n, "correct": True}] * 2 for n in (12000, 1000, 4000))
    answers = {f"{d}{k}": hard if k % 3 == 0 and (d != "choice" or k < 66) else easy if k % 3 == 1 else short for d in c.DOMAINS for k in range(500)}
    table = {f"{d}{k}": answers[f"{d}{k}"] for d in c.DOMAINS for k in range(142)}
    before = settle_lists.fill("test", rows, table)[1]["8-32k"]
    assert before == {"math": 48, "code": 48, "choice": 24}
    asked = []
    for n in (4, 5, 6):
        now = settle_lists.next_round("test", rows, table, ends[str(n)])
        asked.append(collections.Counter(r["domain"] for r in now))
        table.update({r["id"]: answers[r["id"]] for r in now})
    got, want, count, _ = settle_lists.fill("test", rows, table)
    assert want["8-32k"] == {"math": 49, "code": 49, "choice": 22} and collections.Counter(r["domain"] for r in got if r["bucket"] == "8-32k") == want["8-32k"]
    assert asked[0] == {"choice": 358} and 0 < asked[1]["math"] < 20 and not asked[2] and count["math"] < 170, asked
    # the replication: only questions with 20 replies, a quarter to three quarters of them right
    chance = {f"m{k}": rng.random() for k in range(800)}
    rows, table, spent = [{"id": q, "domain": "math"} for q in chance], {}, 0
    for n in range(5):
        for r in settle_lists.next_round("rep", rows, table, c.DOMAINS if n == 4 else ()):
            assert n < 4 or r["want"][0] == 6, "the last round begins nothing new"
            table.setdefault(r["id"], []).extend({"correct": rng.random() < chance[r["id"]]} for _ in range(r["want"][1]))
            spent += r["want"][1]
    good = [q for q, t in table.items() if settle_lists.middle(t)]
    assert len(good) >= 50 and all(5 <= sum(x["correct"] for x in table[q]) <= 15 for q in good), len(good)
    print(f"    screening: rounds of {asked}; replication {spent} replies for {len(good)} questions")
    c.PLAN.clear()
    c.PLAN.update(old)


def test_lists():
    """Questions used before are found, and a missing file of them stops everything."""
    from stopping.long_tasks import MATH_SUFFIX, user
    here, smoke, plan = os.getcwd(), c.SMOKE, c.PLAN.copy()
    (WORK / "lists").mkdir()
    os.chdir(WORK / "lists")
    try:
        c.SMOKE = False
        assert "data/long_val_all.jsonl" in refuses(settle_lists.earlier)
        old = "A farmer has forty two sheep and sells eleven of them on a rainy Monday morning in the north"
        for path in settle_lists.FORBIDDEN:
            c.write_rows(path, [{"prompt": user(f"nothing of interest in {path} at all" + MATH_SUFFIX)}])
        c.write_rows("data/long_val_all.jsonl", [{"prompt": user(old + MATH_SUFFIX)}])
        paths, absent = settle_lists.earlier()
        drop = settle_lists.overlap(paths)
        assert not absent and drop(old + ", as told.") and not drop("Seven painters share nine brushes and three buckets of blue paint equally among all")
        new = "Seven painters share nine brushes and three buckets of blue paint equally among all"
        kept = settle_lists.without_twins([{"prompt": user(t)} for t in (old, new, "Once more: " + new)])
        assert len(kept) == 2
        # a second look: what every question of a kind says may be no twin of any one question and still be too much against all together
        said = "Which of the following is the best next step in the care of this patient"
        told = [{"id": str(k), "prompt": user(" ".join(f"sign{k}n{n}" for n in range(30)) + ". " + said)} for k in range(4)]
        alone = {"id": "alone", "prompt": user(" ".join(f"other{n}" for n in range(30)))}
        assert len(settle_lists.without_twins(told + [alone])) == 5 and settle_lists.clear_of(told[:2], told[2:] + [alone]) == [alone]
        c.write_rows("first.jsonl", told[:2])
        drop = settle_lists.overlap([Path("first.jsonl")])
        assert [r for r in told[2:] + [alone] if not drop(settle_lists.question_text(r))] == [alone], "the same limit as the last check"
        Path("first.jsonl").unlink()
        # fewer than eight words, and a last line that nobody ended
        Path("data/long_val_all.jsonl").write_text(json.dumps({"prompt": user("Compute 3 + 4." + MATH_SUFFIX)}), encoding="utf-8")
        drop = settle_lists.overlap(paths)
        assert drop("compute 3 + 4") and not drop("Compute 3 + 5.")
        # to go without a file needs a line in the registration
        Path("data/train.jsonl").unlink()
        os.environ["MISSING_OK"] = "data/train.jsonl"
        assert "needs a line" in refuses(settle_lists.earlier)
        Path("PREREGISTRATION.md").write_text("MISSING_OK data/train.jsonl lost with the old disk\n", encoding="utf-8")
        assert settle_lists.earlier()[1] == ["data/train.jsonl"]
        # the second look needs its hundred new long questions
        c.PLAN.update({"min_second": 100, "min_long": 100})
        for kind in ("test", "test2"):
            c.write_rows(c.ROOT / kind / "candidates.jsonl", [])
            assert "long questions" in refuses(settle_lists.final, kind)
    finally:
        os.chdir(here)
        os.environ.pop("MISSING_OK", None)
        c.SMOKE = smoke
        c.PLAN.clear()
        c.PLAN.update(plan)
        shutil.rmtree(c.ROOT / "test", ignore_errors=True)
        shutil.rmtree(c.ROOT / "test2", ignore_errors=True)


def production(**more):
    """The registered numbers instead of the smoke run's, for as long as the block lasts."""
    import contextlib
    import subprocess

    @contextlib.contextmanager
    def block():
        plan, smoke = c.PLAN.copy(), c.SMOKE
        code = "import json, sys; sys.path.insert(0, sys.argv[1]); from stopping import settle_common as c; print(json.dumps(c.PLAN))"
        real = json.loads(subprocess.run([sys.executable, "-c", code, str(REPO)], capture_output=True, text=True, check=True,
                                         env={k: v for k, v in os.environ.items() if k not in ("SMOKE", "SETTLE_ROOT", "SETTLE_CKPT")}).stdout)
        c.PLAN.update({**real, "deep": tuple(real["deep"]), **more})
        c.SMOKE = False
        try:
            yield
        finally:
            c.PLAN.clear()
            c.PLAN.update(plan)
            c.SMOKE = smoke
            for name in ("lists", "test", "test2", "train", "probe"):
                shutil.rmtree(c.ROOT / name, ignore_errors=True)
            for name in ("first_look", "second_look"):
                for end in ("json", "md"):
                    (c.ROOT / f"{name}.{end}").unlink(missing_ok=True)
    return block()


def test_form_places():
    """The registered numbers can be met: without the earlier calibration too there are 500 places for the choice of the form,
    also when a quarter of the chains is of no use. (A smoke run cannot show this: it does not ask for 500.)"""
    with production():
        c.write_rows(c.ROOT / "train" / "candidates.jsonl", [{"id": f"{d}{k}", "domain": d} for k in range(400) for d in c.DOMAINS])
        settle_lists.probe()
        asked = c.read_rows(c.ROOT / "probe" / "questions.jsonl")
        useful = [r["id"] for r in asked if r["domain"] != "code"][::4] + [r["id"] for r in asked if r["domain"] != "code"][1::4] + [r["id"] for r in asked if r["domain"] != "code"][2::4]
        assert len(settle_labels.pick_ends({q: list(range(40, 900, 60)) for q in useful}, c.PLAN["form_places"])) >= c.PLAN["form_places"]
        few = settle_labels.pick_ends({q: list(range(40, 900, 60)) for q in useful[:100]}, 500)
        assert len(few) == 500 and len(set(few)) == 500, "five of each where three are too few"
    # exactly two points apart is not below two points
    assert settle_labels.choose_form({"as_is": [1] * 323 + [0] * 177, "newline": [1] * 313 + [0] * 187})[0] == "as_is"
    assert settle_labels.choose_form({"as_is": [1] * 322 + [0] * 178, "newline": [1] * 313 + [0] * 187})[0] == "newline"


def test_form_order():
    """The same chains in another order in the file - a restart, another number of cards - give the same 500 places."""
    text = "<think>\n" + "".join(f"We add one more to item {k}.\n\n" * 3 for k in range(12)) + "</think>\n\nIt is \\boxed{42}.<|im_end|>"
    from stopping.long_tasks import MATH_SUFFIX, user
    ids, stream, seen = enc(text), c.Stream, []
    rows = [{"id": f"q{k}", "sample": 0, "token_ids": ids, "tokens": len(ids), "thinking_tokens": ids.index(CLOSE) + 1, "closed": True, "finished": True} for k in range(30)]
    c.write_rows(c.ROOT / "probe" / "questions.jsonl", [{"id": r["id"], "prompt": user("How many?" + MATH_SUFFIX), "answer": "42", "task": "math_boxed", "domain": "math"} for r in rows])
    c.Stream = FakeStream
    try:
        for order in (rows, rows[::-1]):
            c.write_rows(c.ROOT / "probe" / "replies.jsonl", order)
            settle_labels.run_form()
            seen.append((c.read_rows(settle_labels.PLACES), settle_labels.FORM.read_text()))
            settle_labels.FORM.unlink()
    finally:
        c.Stream = stream
        shutil.rmtree(c.ROOT / "probe")
    assert seen[0] == seen[1] and len(seen[0][0]) == c.PLAN["form_places"]


def test_second_look():
    """With 99 new long questions there is no second look and the study is over, properly; with 100 or 120 there is one."""
    for math_, code, choice in ((48, 48, 3), (48, 48, 4), (48, 48, 24)):
        with production():
            rows = [{"id": f"{d}{k}", "domain": d, "part": "x"} for d, n in (("math", math_), ("code", code), ("choice", choice)) for k in range(n)]
            c.write_rows(c.ROOT / "test2" / "candidates.jsonl", rows)
            c.write_rows(c.ROOT / "test2" / "replies.grades.jsonl", [{"id": r["id"], "sample": s, "thinking_tokens": 12000, "correct": True} for r in rows for s in (0, 1)])
            if len(rows) < 100:
                try:
                    settle_lists.final("test2")
                    raise AssertionError("99 were enough")
                except c.Ends as end:
                    assert end.code == c.ENDS and json.loads((c.ROOT / "second_look.json").read_text())["final"]
            else:
                settle_lists.final("test2")
                assert len(c.read_rows(c.ROOT / "lists" / "test2.jsonl")) == len(rows) and (c.ROOT / "lists" / "test2.shares.json").exists()


def test_budget():
    import numpy as np
    best = settle_cap.budget_for
    # the mean falls when a reply is no longer cut: 4 and 14 both give 24 tokens, and the larger one is right
    assert best([(13, 14, "g", None), (100, 101, "g", None)], 24, {"g": 20}) == 14
    rows = [(t, t + 300, "g", None) for t in (500, 1500, 4000, 9000)]
    plain = lambda b: sum(whole if t <= b else b + 200 for t, whole, *_ in rows) / 4  # noqa: E731
    curve = settle_cap.means(rows, {"g": 200})
    assert all(abs(curve[b] - plain(b)) < 1e-6 for b in (1, 499, 500, 501, 3999, 4000, 8999, 9000))
    for target in (900.0, 2000.0, 3000.0):
        b = best(rows, target, {"g": 200})
        assert abs(plain(b) - target) <= min(abs(plain(k) - target) for k in range(1, 9001)) + 1e-6
    assert best(rows, 10 ** 6, {"g": 200}) == 9000
    ends = np.array([100, 250, 400])
    assert [settle_cap.cut_at(b, ends) for b in (50, 100, 399, 480)] == [50, 100, 250, 400]
    curve = settle_cap.means([(500, 800, "g", ends)], {"g": 10})
    assert [curve[b] for b in (50, 100, 399, 480, 500)] == [60, 110, 260, 410, 800]


def test_arm():
    """An arm needs exactly its samples: not the same ones twice, not others."""
    def write(name, samples):
        c.write_rows(WORK / f"{name}.grades.jsonl", [{"id": "q", "sample": s, "correct": True, "tokens": 10, "thinking_tokens": 5, "finished": True,
                                                      "status": "PASS", "closes": 1} for s in samples])
        return WORK / f"{name}.jsonl"
    get = settle_report.arm
    assert get([write("x", (0, 1)), write("y", (2, 3))], {"q": {}}, 4)["q"]["right"] == 1
    refuses(get, [write("x", (0, 1)), write("y", (1, 2))], {"q": {}}, 4)
    refuses(get, [write("x", (0, 1)), write("y", (3, 4))], {"q": {}}, 4)
    assert get([write("x", (0, 1))], {"q": {"most": 2}}, 4) and get([write("y", (2, 3))], {"q": {}}, 2, 2)


def test_curve():
    """Right within a budget: a reply counts from its own length on, a capped one never."""
    replies = [(True, 1500, True), (True, 9000, True), (False, 3000, True), (False, c.PLAN["cap_test"], False)]
    c.write_rows(WORK / "k.grades.jsonl", [{"id": "q", "sample": s, "correct": right, "tokens": n, "thinking_tokens": n - 9, "finished": done,
                                            "status": "PASS", "closes": 1} for s, (right, n, done) in enumerate(replies)])
    old, c.PLAN["cap_test"] = c.PLAN["cap_test"], 32768
    try:
        assert settle_report.budgets() == [1024, 2048, 4096, 8192, 16384, 32768]
        base = settle_report.arm([WORK / "k.jsonl"], {"q": {}}, 4)
        assert [base["q"][f"within {b}"] for b in settle_report.budgets()] == [0, 0.25, 0.25, 0.25, 0.5, 0.5] and base["q"]["right"] == 0.5
        fast = {"q": dict(base["q"], **{f"within {b}": 0.5 for b in (2048, 4096, 8192)})}
        lines, found = settle_report.curve({"q": {"bucket": settle_report.LONG, "domain": c.DOMAINS[0]}}, {"STATE": fast, "Fixed cap": fast, "STATE seed 0": fast}, base)
        assert found["all"]["STATE minus base"]["4096"][0] == 25 and found["all"]["STATE minus base"]["32768"][0] == 0
        assert set(found["all"]) == {"Base", "STATE", "STATE minus base"} and set(found) == {"all", c.DOMAINS[0]} and any("4,096" in x for x in lines)
    finally:
        c.PLAN["cap_test"] = old


def test_verdict():
    v, good, much = settle_report.verdict_of, (5, 1, 9), (25, 15, 35)
    assert v((-6, -9, -3), much, good, good) == "COLLAPSES" and v((-6, -13, 1), much, good, good) == "UNDECIDED"
    assert v((-1, -4, 2), much, good, good) == "HOLDS WITHIN 5 POINTS" and v((-3, -6, 0), much, good, good) == "UNDECIDED"
    # no gain needs evidence of its own; not knowing is not the same
    assert v((-1, -4, 2), (6, 3, 9), good, good) == "SAFE, NO GAIN" and v((-1, -4, 2), (9, 5, 13), good, good) == "UNDECIDED"
    assert v((-1, -4, 2), much, good, (0, -2, 1)) == "SAFE, NO GAIN" and v((-1, -4, 2), much, good, (3, -1, 7)) == "UNDECIDED"
    # exactly on the limits, whatever floating point makes of them
    assert v((-5.0, -8, -1), much, good, good) == "COLLAPSES" and v((-1, -5.0, 2), much, good, good) == "UNDECIDED"
    assert v((-5.0 - 1e-13, -8, -1), much, good, good) == v((-5.0 + 1e-13, -8, -1), much, good, good) == "COLLAPSES"
    assert v((-1, -4, 2), (20, 100 * (1 - 90 / 100), 30), good, good) == "HOLDS WITHIN 5 POINTS"
    assert v((-1, -4, 2), much, good, (3, 1e-13, 7)) == "UNDECIDED"
    # surely above 0 and surely below 2 points: a difference, but not one that counts as better
    assert v((-1, -4, 2), much, (1, 0.2, 1.8), (2.5, 1, 4)) == "SAFE, NO GAIN" and v((-1, -4, 2), much, (1.5, 0.2, 2.8), good) == "UNDECIDED"
    rng = random.Random(5)
    for _ in range(3000):
        caps = [(m, m - w, m + w) for m, w in ((rng.uniform(-4, 6), rng.uniform(0, 4)) for _ in range(2))]
        read = settle_report.readings((-1, -4, 2), much, *caps)["cap"]
        assert read != "BETTER" or not any(x[2] < 2 for x in caps)
    # a cap that cannot be brought to STATE's tokens decides nothing
    assert settle_report.readings((-1, -4, 2), (-10, -14, -6), None, None)["cap"] == "NOT COMPARABLE"
    assert v((-1, -4, 2), (-10, -14, -6), None, None) == "SAFE, NO GAIN" and v((-1, -4, 2), much, None, good) == "UNDECIDED"
    # a method is built on STATE only when mathematics and code each hold and save
    on, held = settle_report.goes_on, "HOLDS WITHIN 5 POINTS"
    assert on(held, {"math": ((-1, -5, 3), much), "code": ((0, -3, 3), much)}) == []
    assert "math" in on(held, {"math": ((-11.1, -15, -7), much), "code": ((0, -3, 3), much)})[0]
    assert "code" in on(held, {"math": ((-1, -5, 3), much), "code": ((0, -3, 3), (6, -1, 13))})[0]
    wide = settle_report.interval(settle_report.points, [0.4, 0.6, 0.1, 0.9] * 20, [0.5] * 80, level=settle_report.DECIDE)
    usual = settle_report.interval(settle_report.points, [0.4, 0.6, 0.1, 0.9] * 20, [0.5] * 80)
    assert wide[1] < usual[1] and wide[2] > usual[2] and wide[0] == usual[0]
    value, low, high = settle_report.weighted([(0.75, [4.0] * 10), (0.25, [-8.0] * 5)])
    assert abs(value - 1) < 1e-9 and abs(low - 1) < 1e-9 and abs(high - 1) < 1e-9
    rng = random.Random(0)
    base = [rng.random() for _ in range(120)]
    value, low, high = settle_report.interval(settle_report.points, [b - 0.1 for b in base], base)
    assert abs(value + 10) < 1e-6 and abs(low + 10) < 1e-6 and abs(high + 10) < 1e-6
    value, low, high = settle_report.interval(settle_report.saved, [70.0] * 50, [100.0] * 50)
    assert abs(value - 30) < 1e-9


def test_mixture():
    """All long questions: the registered mix of domains, however many of each were found."""
    groups = {(d, k): ["q"] for d in ("math", "code", "choice") for k in ("solved", "unsolved")}
    places = {"math": 48, "code": 48, "choice": 24}
    look = {"math": {"solved": 30, "unsolved": 10}, "code": {"solved": 10, "unsolved": 30}, "choice": {"solved": 5, "unsolved": 0}}
    cells, without, gone = settle_report.mixture(groups, [look], places)
    got = {(d, k): w for w, d, k in cells}
    assert not without and not gone and abs(sum(got.values()) - 1) < 1e-9 and abs(got["math", "solved"] - 0.3) < 1e-9 and abs(got["code", "unsolved"] - 0.3) < 1e-9
    second = {d: {"solved": 0, "unsolved": 40} for d in places}
    assert abs({(d, k): w for w, d, k in settle_report.mixture(groups, [look, second], places)[0]}["math", "solved"] - 0.4 * 30 / 80) < 1e-9, "both looks count"
    # a domain with long questions that were all missed keeps its weight; one without any has none
    only = dict(look, code={"solved": 0, "unsolved": 9}, choice={"solved": 0, "unsolved": 0})
    cells, without, _ = settle_report.mixture(groups, [only], places)
    assert without == ["choice"] and abs({(d, k): w for w, d, k in cells}["code", "unsolved"] - 0.5) < 1e-9
    assert settle_report.mixture({**groups, ("code", "unsolved"): []}, [only], places)[2] == ["code unsolved"]


def test_caps_gap():
    """The simulation's gap to the caps is the gap that is left after chances are cut to 0-1, not the one put in."""
    import numpy as np
    from stopping import settle_power as power
    for change, spread, gap in ((-1, 5, 0), (-3, 20, 12)):
        shift, cap = power.shifts_for(change, spread, gap)
        rng = np.random.default_rng(7)
        rows = np.hstack([power.ask(rng, shift, spread, rng.normal(0, power.SEED_SD, 3), 22, cap) for _ in range(1500)]).mean(1)
        assert abs(100 * (rows[0] - rows[1]) - change) < 0.5 and all(abs(100 * (rows[0] - r) - gap) < 0.5 for r in rows[4:]), rows
    assert power.shifts_for(-1, 5, 0)[1] > 0.5, "without a shift the cut alone puts the caps behind"


def test_next_budget():
    """The search for the fixed cap's budget ends at STATE's tokens also where the forced answers' length depends on the budget."""
    def search(total, guess, target, tries=settle_cap.TRIES):
        seen, asked = {}, []
        while len(asked) < tries:
            budget = settle_cap.next_budget(guess(seen), seen, target)
            if budget is None:
                break
            assert budget not in seen and budget > 0
            asked.append(budget)
            seen[budget] = total(budget)
            if abs(seen[budget] / target - 1) <= 0.01:
                return asked
        return None
    # the audit's case: 9,600 gives 800 more, 9,200 gives 400 more, and the guess jumps between them for ever
    answer = lambda b: b - 8800  # noqa: E731
    jump = lambda seen: 10000 - answer(list(seen)[-1]) if seen else 9600  # noqa: E731
    assert search(lambda b: b + answer(b), jump, 10000) == [9600, 9200, 9400]
    rng = random.Random(4)
    for _ in range(300):                    # a rising mean with steps, and guesses that are of no use at all
        target, slope, start = rng.randint(2000, 15000), rng.uniform(0.3, 1.5), rng.uniform(0, 1500)
        assert search(lambda b: start + slope * (b - b % 7), lambda seen: rng.choice([100, 40000, 9000]), target, 40), (target, slope, start)  # noqa: B023
    assert settle_cap.next_budget(10, {10: 90.0, 11: 120.0}, 100) is None


def test_label_gate():
    """Too costly, enough data or not, and only boundaries that training keeps."""
    def write(rows):
        labels, own, fresh = [], [], []
        for q, domain, y, room, before, after in rows:
            fresh.append({"id": q, "sample": c.CONTROL, "correct": before})
            labels.append({"id": q, "sample": 0, "domain": domain, "end": 6000, "cuts": [1000, 2000, 7900][:len(y)], "y": y, "room": room, "right": y, "right_end": 1,
                           "open": [0] * len(y), "open_end": 0, "zero_end": 0})
            own.append({"id": q, "sample": 0, "correct": before})
            fresh.append({"id": q, "sample": 0, "correct": after})
        for name, table in (("labels", labels), ("replies.grades", own), ("fresh.grades", fresh)):
            c.write_rows(c.ROOT / "train" / f"{name}.jsonl", table)
        settle_report.labels(train_only=True)
        return json.loads((c.ROOT / "labels.check.json").read_text())
    with production():
        fine = [(f"{d}{k}", d, [0, 1, 1], 8000, True, k % 40 > 0) for d in c.DOMAINS for k in range(40)]
        assert write(fine) == {"passed": True, "too costly": [], "not enough data": []}
        assert write([r for r in fine if r[1] != "code"] + [(f"code{k}", "code", [0, 0, 0], 8000, True, True) for k in range(40)])["not enough data"] == ["code"]
        assert write([r for r in fine if r[1] != "math"] + [(f"math{k}", "math", [0, 1, 1], 8000, True, k % 2 > 0) for k in range(40)])["too costly"] == ["math"]
        # the only early stops lie where training has cut the chain off
        late = write([r for r in fine if r[1] != "math"] + [(f"math{k}", "math", [0, 0, 1], 7800, True, False) for k in range(40)])
        assert late["not enough data"] == ["math"] and not late["too costly"]
        assert write([r for r in fine if r[1] != "code"])["not enough data"] == ["code"], "a domain without any chain"
        c.write_rows(c.ROOT / "train" / "fresh.grades.jsonl", [r for r in c.read_rows(c.ROOT / "train" / "fresh.grades.jsonl") if r["sample"] < c.CONTROL])
        assert "no fresh answer" in refuses(settle_report.labels, True)
        # what is lost by answering anew at all, at the chain's own end too, is not the stop's fault
        write(fine)
        path = c.ROOT / "train" / "fresh.grades.jsonl"
        c.write_rows(path, [dict(r, correct=r["correct"] and int(r["id"].lstrip("abcdefghijklmnopqrstuvwxyz")) % 3 > 0) for r in c.read_rows(path)])
        settle_report.labels(True)
        assert json.loads((c.ROOT / "labels.check.json").read_text())["passed"]
        # the first stop also asks for the answers behind it: one of them cut off, and both labels rest on it
        write(fine)
        path = c.ROOT / "train" / "labels.jsonl"
        c.write_rows(path, [dict(r, open=[0, 0, 1]) for r in c.read_rows(path)])
        settle_report.labels(True)
        assert (c.ROOT / "labels.train.md").read_text(encoding="utf-8").count("100.0% of the stop labels rest on") == 3
        # another order of the file, the same intervals
        said = (c.ROOT / "labels.train.md").read_text(encoding="utf-8")
        c.write_rows(path, c.read_rows(path)[::-1])
        settle_report.labels(True)
        assert (c.ROOT / "labels.train.md").read_text(encoding="utf-8") == said
    (c.ROOT / "labels.check.json").unlink()


def study_files(change, saving, cap_gap=(-15, -15), signal=False, seed=0):
    """Every file the report reads, with made-up grades of a study of the registered size. change, saving: per domain, in
    points and per cent; cap_gap: the two caps' accuracy against STATE's."""
    import numpy as np
    rng, root = np.random.default_rng(seed), c.ROOT
    questions = [{"id": f"{d}:{b}:{k}", "domain": d, "bucket": b} for b in c.BUCKETS for d, n in c.PLAN["test"][b].items() for k in range(n)]
    questions += [{"id": f"{d}:left:{k}", "domain": d, "bucket": "unsolved", "most": 4} for d in c.DOMAINS for k in range(c.PLAN["unsolved"])]
    c.write_rows(root / "lists" / "test.jsonl", questions)
    c.write_rows(root / "lists" / "train.jsonl", [])
    (root / "lists" / "test.empty.json").write_text("{}")
    (root / "lists" / "test.shares.json").write_text(json.dumps({d: {"solved": 60, "unsolved": 20, "screened": 300} for d in c.DOMAINS}))
    (root / "disjoint.test.json").write_text(json.dumps({"list": c.digest(root / "lists/test.jsonl"), "train": c.digest(root / "lists/train.jsonl"), "absent": []}))
    size = {q["id"]: int({"<2k": 1000, "2-8k": 4000}.get(q["bucket"], 0) or rng.integers(9000, 26000)) for q in questions}
    chance = {q["id"]: 0.1 if q["bucket"] == "unsolved" else 0.9 for q in questions}

    def arm(name, first, count, shift, save, wanted=lambda q: True):
        rows = []
        for q in filter(wanted, questions):
            d, tokens = q["domain"], int(size[q["id"]] * (1 - save(q["domain"]) / 100))
            right = min(1.0, max(0.0, chance[q["id"]] + shift(d) / 100))
            for s in range(first, min(first + count, q.get("most", 99))):
                rows.append({"id": q["id"], "sample": s, "correct": bool(rng.random() < right), "tokens": tokens + 300, "thinking_tokens": tokens, "finished": True,
                             "status": "PASS", "closes": 1})
        c.write_rows(root / "test" / f"{name}.grades.jsonl", rows)
    none, change_, saving_ = (lambda d: 0), change.__getitem__, saving.__getitem__
    arm("base_a", 0, 8, none, none)
    arm("base_b", 8, 8, none, none)
    for s in c.PLAN["seeds"]:
        arm(f"s{s}", 0, 8, change_, saving_)
    for name, gap in zip(("cap", "cap_paragraph"), cap_gap):
        arm(name, 0, 16, lambda d: change_(d) + gap, lambda d: max(0, saving_(d)), lambda q: q["bucket"] != "unsolved")  # noqa: B023 -- used at once
        (root / "test" / f"{name}.budget.json").write_text(json.dumps({b: {"budget": 1, "cap_tokens": 1, "state_tokens": 1} for b in c.BUCKETS}))
    arm("confsft", 0, 8, none, lambda d: 10)
    for name in ("weak", "brief"):
        arm(name, 0, 4, none, lambda d: 10, lambda q: q["bucket"] == "8-32k")
    labels = [{"id": q["id"], "sample": s, "cuts": cuts, "y": [int(x > turn) for x in cuts], "right": [int(x > turn) for x in cuts], "right_end": 1}
              for q in questions if signal and q["bucket"] == "8-32k" for s in range(4)
              for cuts, turn in [(list(range(8200 + int(rng.integers(0, 60)), size[q["id"]], 90)), rng.integers(9000, 20000))]]
    c.write_rows(root / "test" / "labels.jsonl", labels)
    for name in ("base", "s0", "s1", "s2", "confsft"):
        c.write_rows(root / "test" / "scores" / f"{name}.jsonl", [{"id": r["id"], "sample": r["sample"], "cuts": r["cuts"],
                     "scores": [float(rng.normal() + 2 * y * (name[0] == "s")) for y in r["y"]]} for r in labels])


def test_report():
    """The whole report on a study of the registered size whose truth is known: the answer is fixed before."""
    same = lambda x: dict.fromkeys(c.DOMAINS, x)  # noqa: E731
    draws, public, settle_report.registered = settle_report.DRAWS, settle_report.registered, lambda: {"commit": "0" * 40, "seen on the server": True}
    settle_report.DRAWS = 1000
    cases = {"shorter and as good": (same(0), same(35), (-15, -15), "HOLDS WITHIN 5 POINTS", None),
             "shorter, mathematics lost": ({"math": -35, "code": 0, "choice": 0}, same(35), (-15, -15), "COLLAPSES", "accuracy in math"),
             "the average hides a loss in mathematics": ({"math": -6, "code": 1, "choice": 1}, {"math": 50, "code": 25, "choice": 20}, (-15, -15), "HOLDS WITHIN 5 POINTS", "accuracy in math"),
             "nothing saved": (same(0), same(2), (-15, -15), "SAFE, NO GAIN", "the verdict"),
             "more tokens than the base": (same(0), same(-15), (-15, -15), "SAFE, NO GAIN", "a saving in code"),
             "one per cent more tokens than the base": (same(0), same(-1), (-15, -15), "SAFE, NO GAIN", "a saving in code"),
             "one cap is as good": (same(0), same(35), (-15, 3), "SAFE, NO GAIN", "the verdict"),
             "too close to tell": (same(-4), same(35), (-15, -15), "UNDECIDED", "the verdict")}
    try:
        for name, (change, saving, gap, verdict, lacks) in cases.items():
            with production():
                study_files(change, saving, gap, signal=name == "shorter and as good")
                settle_report.verdict(False)
                got = json.loads((c.ROOT / "first_look.json").read_text())
                assert got["verdict"] == verdict, (name, got["verdict"], got["decision"])
                assert got["goes_on"] == (lacks is None) and (lacks is None or any(lacks in x for x in got["lacks"])), (name, got["lacks"])
                assert (got["readings"]["cap"] == "NOT COMPARABLE") == ("than the base" in name), name
                assert got["signal_present"] == ("PRESENT" if name == "shorter and as good" else "NOT ENOUGH DATA"), (name, got["signal_present"])
                if name == "shorter and as good":       # one chain without a score: an error, not a smaller sample
                    path = c.ROOT / "test" / "scores" / "s1.jsonl"
                    c.write_rows(path, c.read_rows(path)[1:])
                    assert "s1" in refuses(settle_report.signals, "agreement", 32)
                    # one question has pairs and STATE wins it: no evidence
                    rows = c.read_rows(c.ROOT / "test" / "labels.jsonl")
                    rows = [r for r in rows if r["id"] == rows[0]["id"]]
                    c.write_rows(c.ROOT / "test" / "labels.jsonl", rows)
                    for model in ("base", "s0", "s1", "s2", "confsft"):
                        c.write_rows(path.with_name(f"{model}.jsonl"), [{"id": r["id"], "sample": r["sample"], "cuts": r["cuts"], "scores": [y * (model[0] == "s") for y in r["y"]]} for r in rows])
                    result = {}
                    settle_report.signal_lines(result)
                    assert result["signal_present"] == "NOT ENOUGH DATA"
    finally:
        settle_report.DRAWS, settle_report.registered = draws, public
        (c.ROOT / "disjoint.test.json").unlink(missing_ok=True)


def test_signal():
    def pairs(points, near=256):
        return settle_report.pair_shares(*(list(x) for x in list(zip(*points))[:3]), {"x": [p[3] for p in points]}, near)[0]
    assert settle_report.pair_shares([0, 1, 2], [9000, 9100, 9200], [1, 0, 1], {}, 256)[1] == 2
    assert pairs([(0, 9000, 1, 0.9), (1, 9100, 0, 0.1)])["x"] == 1.0
    assert pairs([(0, 9000, 1, 0.9), (0, 9100, 0, 0.1)]) == {}, "same chain"
    assert pairs([(0, 9000, 1, 0.9), (1, 9257, 0, 0.1)]) == {}, "too far apart"
    # within 256 tokens a clock is not always at 0.5; at the same depth it is
    assert pairs([(0, 9000, 0, 0.5), (1, 9200, 1, 0.5)]) == {"x": 0.5, "clock": 1.0}
    assert pairs([(0, 9000, 0, 0.1), (1, 9000, 1, 0.9)], 0) == {"x": 1.0, "clock": 0.5}
    row = {"y": [0, 1, 1], "right": [1, 0, 0], "right_end": 0}
    assert settle_report.stays(row, "agreement") == [0, 1, 1] and settle_report.stays(row, "correct") == [0, 0, 0]
    assert settle_report.stays({"y": [0, 1, 1], "right": [1, 0, 1], "right_end": 1}, "correct") == [0, 0, 1]
    # the length curve finds a rule of length even when it is not "deeper is likelier", and only from other questions
    old = c.PLAN["deep"]
    c.PLAN["deep"] = (8192, 32768)
    depth = {q: list(range(8200 + 7 * q, 32000, 150)) for q in range(20)}
    settled = {q: [int(d < 15000) for d in v] for q, v in depth.items()}
    settled[0] = [1 - y for y in settled[0]]
    curve = settle_report.length_curve(depth, settled)
    c.PLAN["deep"] = old
    assert curve[1][5] > 0.8 and curve[1][-5] < 0.2 and curve[0][5] > 0.8


def test_fingerprints():
    """A changed number or script makes what was built on it old; a changed report does not."""
    listed = chain.jobs()
    before = chain.fingerprints(listed)
    assert before == chain.fingerprints(chain.jobs())
    c.PLAN["read_tokens"] += 1
    changed = chain.fingerprints(chain.jobs())
    c.PLAN["read_tokens"] -= 1
    assert all(before[n] != changed[n] for n in before)
    original = chain.files_of
    try:
        chain.files_of = lambda s: original(s) + (["new"] if s.endswith("settle_report.py") else [])
        other = chain.fingerprints(chain.jobs())
        assert other["gate"] != before["gate"] and other["base_a"] == before["base_a"]
        chain.files_of = lambda s: original(s) + (["new"] if s.endswith("settle_train.py") else [])
        other = chain.fingerprints(chain.jobs())
        assert other["s0"] != before["s0"] and other["avoid"] == before["avoid"] and other["rep.list"] == before["rep.list"]
    finally:
        chain.files_of = original
    used = [name for name, _ in chain.files_of("stopping/settle_grade.py")]
    assert {"stopping/settle_common.py", "stopping/settle_judge.py", "evaluation/lcb_all_worker.py", "evaluation/lcb_worker.py"} <= set(used), used


def test_altered():
    """A result that is gone or was changed after its job stops the chain; a file that later rounds add to does not."""
    listed = {j.name: j for j in chain.jobs()}
    pair, notes = [listed["test.screen1"], listed["test.screen2"], listed["base_a"]], {}
    look = lambda: chain.altered(pair, lambda name: notes.get(name, {}))  # noqa: E731
    for name, row in (("test.screen1", 1), ("base_a", 7)):
        out = chain.outputs(listed[name])[0]
        with c.appender(out) as stream:
            stream.write(json.dumps({"id": row}) + "\n")
        notes[name] = {"state": "done", "files": chain.manifest(listed[name])}
    screen, base = (chain.outputs(listed[n])[0] for n in ("test.screen1", "base_a"))
    assert screen == chain.outputs(listed["test.screen2"])[0] and look() == []
    with c.appender(screen) as stream:
        stream.write(json.dumps({"id": 2}) + "\n")
    assert look() == []
    c.write_rows(base, [{"id": 8}])
    assert len(look()) == 1
    c.write_rows(base, [{"id": 7}, {"id": 9}])
    assert len(look()) == 1, "longer than its only job left it"
    c.write_rows(base, [{"id": 7}])
    screen.unlink()
    assert "test.screen1" in look()[0]
    # the files that later stages decide by, and weights changed in their middle
    decisions = {"gate": "gate.json", "labels.check": "labels.check.json", "registered": "registered.json", "verdict": "first_look.json", "verdict.more": "second_look.json"}
    weights = c.CKPT / "s0" / "merged" / "model.safetensors"
    weights.parent.mkdir(parents=True, exist_ok=True)
    for name, path in {**{n: c.ROOT / p for n, p in decisions.items()}, "t0": weights}.items():
        path.write_bytes(b"x" * 3000)
        notes = {name: {"state": "done", "files": chain.manifest(listed[name])}}
        look = lambda: chain.altered(list(listed.values()), lambda n: notes.get(n, {}))  # noqa: E731, B023
        assert str(path) in notes[name]["files"] and look() == [], name
        path.write_bytes(b"x" * 1500 + b"y" + b"x" * 1499)
        assert len(look()) == 1, name
        path.unlink()
        assert len(look()) == 1, name
    for job in listed.values():
        chain.outputs(job)
    shutil.rmtree(c.ROOT / "test")


def test_grades_stay():
    """A grade belongs to its reply and to its question's answer."""
    from stopping.long_tasks import MATH_SUFFIX, user
    data, replies = WORK / "gq.jsonl", WORK / "gr.jsonl"
    q = {"id": "a", "prompt": user("What?" + MATH_SUFFIX), "answer": "42", "task": "math_boxed", "domain": "math"}
    say = lambda value: [{"id": "a", "sample": 0, "tokens": 9, "thinking_tokens": 5, "closed": True, "finished": True,  # noqa: E731
                          "token_ids": enc(f"<think>\nSo.\n</think>\n\nIt is \\boxed{{{value}}}.<|im_end|>")}]
    before = sys.argv
    sys.argv = ["settle_grade.py", "--data", str(data), "--replies", str(replies)]
    try:
        c.write_rows(data, [q])
        c.write_rows(replies, say(42))
        settle_grade.main()
        settle_grade.main()
        assert c.read_rows(settle_grade.grades_path(replies))[0]["correct"]
        c.write_rows(replies, say(41))
        assert "other replies" in refuses(settle_grade.main)
        c.write_rows(replies, [dict(r, finished=False) for r in say(42)])
        assert "other replies" in refuses(settle_grade.main), "the same tokens, but called unfinished"
        c.write_rows(replies, say(42))
        c.write_rows(data, [dict(q, answer="41")])
        assert "questions" in refuses(settle_grade.main)
    finally:
        sys.argv = before


def test_plan():
    listed = chain.jobs()
    names = [j.name for j in listed]
    assert len(set(names)) == len(names)
    for stage in chain.STAGES:
        mine = [j for j in listed if j.stage == stage]
        one, two = chain.simulate(mine, 1), chain.simulate(mine, 2)
        assert two[0] <= one[0] and abs(one[1] - two[1]) < 1e-6 and chain.simulate(mine, 2, True)[0] >= two[0] - 1e-9
    for job in listed:
        assert (REPO / job.command[0]).exists(), job.command


def test_cards():
    """A card is given back once, and never one that still has work."""
    runner = chain.Runner(("check",), ["0", "1"])
    cards = [j for j in runner.mine if j.kind == "card"]
    runner.idle_cards()
    assert runner.free == ["0", "1"]
    for job in cards[:-1]:
        runner.mark(job.name, "done")
    for _ in range(3):
        runner.idle_cards()
    assert len(runner.free) == 1
    # done by another version: refused, or accepted for a reason that is kept
    c.PLAN["read_tokens"] += 1
    try:
        assert "--accept" in refuses(chain.Runner, ("check",), ["0"])
        chain.Runner(("check",), ["0"], reason="only a test")
        chain.Runner(("check",), ["0"])
        assert "only a test" in (c.ROOT / "accepted.tsv").read_text()
    finally:
        c.PLAN["read_tokens"] -= 1
        (c.ROOT / "accepted.tsv").unlink(missing_ok=True)
        shutil.rmtree(c.ROOT / "done")


def test_ends():
    """An ending the registration foresees is no fault: not tried again, not called failed. Other codes are tried once more."""
    import time
    runner = chain.Runner(("check",), ["0"])
    jobs = {j.name: j for j in runner.mine}
    for name, code in (("where", c.ENDS), ("probe", 1)):
        runner.log(jobs[name]).write_text("a reason\n")
        runner.running[name] = (jobs[name], SimpleNamespace(poll=lambda code=code: code), None, time.time())
        runner.tries[name] = 1
        runner.check(name)
    assert runner.ended == "where" and runner.failed is None and not runner.running and not runner.done("where")
    # the final "undecided" that a screening writes is guarded as well
    late = next(j for j in runner.all if j.name == "test2.list")
    (c.ROOT / "second_look.json").write_text("{}")
    runner.mark("test2.list", "ended", files=chain.manifest(late, ended=True))
    chain.Runner(("check",), ["0"])
    (c.ROOT / "second_look.json").write_text('{"final": true}')
    assert "second_look.json" in refuses(chain.Runner, ("check",), ["0"])
    (c.ROOT / "second_look.json").unlink()
    # a repeat names its fault and a commit that is there
    assert chain.explained(2, f"x\nAttempt 2: the loss was averaged over every chain, corrected in {chain.commit()}\n")
    for line in ("Attempt 2:", f"Attempt 2: {chain.commit()}", "Attempt 2: the loss was averaged over every chain, corrected in 0123456789", f"Attempt 3: the loss was averaged over every chain, corrected in {chain.commit()}"):
        assert not chain.explained(2, line), line
    # the real stages want the tests and the smoke run, passed with the code that is here
    here, chain.HERE = chain.HERE, WORK / "receipts"
    chain.HERE.mkdir()
    try:
        chain.code_print, old = (lambda reports=True: f"now {reports}"), chain.code_print
        assert "settle_test.py" in refuses(chain.tested)
        for name in chain.RECEIPTS:
            chain.receipt(name)
        chain.tested()
        chain.machine, cards = (lambda: ["another card"]), chain.machine
        assert "cards" in refuses(chain.tested)
        chain.machine = cards
        chain.code_print = lambda reports=True: f"later {reports}"
        assert "other code" in refuses(chain.tested)
    finally:
        chain.HERE, chain.code_print = here, old
    assert chain.code_print(True) != chain.code_print(False)
    shutil.rmtree(c.ROOT / "done")


def test_registered():
    """The lists count as public only in a commit that the server has, on whatever branch is checked out."""
    import subprocess
    here, folder = os.getcwd(), WORK / "git"
    git = lambda *words: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *words], check=True, capture_output=True, cwd=folder)  # noqa: E731
    subprocess.run(["git", "init", "-q", "--bare", str(WORK / "server.git")], check=True)
    folder.mkdir()
    git("init", "-q", "-b", "settle-study")
    git("remote", "add", "origin", str(WORK / "server.git"))
    note = folder / "PREREGISTRATION.md"
    note.write_text("nothing yet\n")
    git("add", "."), git("commit", "-qm", "1"), git("push", "-q", "-u", "origin", "settle-study")
    for kind in ("train", "test"):
        c.write_rows(c.ROOT / "lists" / f"{kind}.jsonl", [{"id": kind}])
    lists = {k: c.digest(c.ROOT / "lists" / f"{k}.jsonl") for k in ("train", "test")}
    c.write_rows(c.ROOT / "disjoint.test.json", [{"list": lists["test"], "train": lists["train"], "absent": []}])
    os.chdir(folder)
    try:
        assert "add the SHA-256" in refuses(settle_report.registered)
        git("switch", "-q", "-c", "someone/lists")
        note.write_text(f"- train: {lists['train']}\n- test: {lists['test']}\n")
        git("commit", "-qam", "2")
        assert "upstream" in refuses(settle_report.registered), "not pushed at all"
        git("push", "-q", "-u", "origin", "someone/lists")
        assert settle_report.registered()["lists"] == lists
        (c.ROOT / "registered.json").unlink()
        (WORK / "server.git").rename(WORK / "away.git")
        assert "could not be asked" in refuses(settle_report.registered)
    finally:
        os.chdir(here)
        shutil.rmtree(c.ROOT / "lists")
        (c.ROOT / "disjoint.test.json").unlink()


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
        words = lambda kind: " ".join(f"{tag}{kind}{k}w{n}" for n in range(12))  # noqa: E731, B023 -- no two questions share eight words
        rows.append({"prompt": user(f"{words('m')}: what is 40 plus 2?" + MATH_SUFFIX), "answer": "42", "task": "math_boxed", "source": "t", "part": "dm_5"})
        rows.append({"prompt": user(CODE_PREFIX + f"{words('p')}: print x plus one."), "answer": "", "task": "code_io", "source": "t", "part": "cf_1",
                     "tests": [{"input": f"{x}\n", "output": f"{x + 1}\n"} for x in (1, 5)]})
        rows.append({"prompt": user(f"{words('q')}: which one?\n\nA. no\nB. yes{CHOICE_SUFFIX}"), "answer": "B", "task": "multiple_choice", "source": "t", "part": "medqa"})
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
    (c.ROOT / "avoid.json").write_text(json.dumps({"files": {}, "absent": []}))         # "pools test" is not run: it needs the sources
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
        if job.name == "cap":           # killed before its end: what was cut is used again, the result is the same
            path, tries = c.ROOT / "test" / "cap.jsonl", c.ROOT / "test" / "cap.tries.jsonl"
            whole, data = c.keyed(c.read_rows(path)), tries.read_bytes()
            path.unlink()
            tries.write_bytes(data[:len(data) // 2])
            run_job(job)
            assert c.keyed(c.read_rows(path)) == whole
            assert len({(r["id"], r["sample"], r["budget"]) for r in c.read_rows(tries)}) == len(c.read_rows(tries))
    screen = c.keyed(c.read_rows(c.ROOT / "test" / "replies.jsonl"))
    arm = c.keyed(c.read_rows(c.ROOT / "test" / "base_a.jsonl"))
    assert any(k in screen for k in arm) and all(screen[k]["token_ids"] != arm[k]["token_ids"] for k in arm if k in screen), "screening replies came back"
    used = {r["id"] for r in c.read_rows(c.ROOT / "lists" / "train.jsonl")}
    assert not used & {r["id"] for r in c.read_rows(c.ROOT / "lists" / "both.jsonl")}
    first, second = (json.loads((c.ROOT / f"{n}_look.json").read_text()) for n in ("first", "second"))
    assert first["verdict"] in ("COLLAPSES", "HOLDS WITHIN 5 POINTS", "SAFE, NO GAIN", "UNDECIDED") and first["8-32k"]["STATE"]["saving"][0] > 15
    assert set(first["readings"]) == {"accuracy", "saving", "cap"} and set(first["budget"]) == set(settle_report.CAPS)
    print("    budgets:", {name: {b: (v["budget"], round(v["cap_tokens"] / v["state_tokens"], 3)) for b, v in table.items()} for name, table in first["budget"].items()})
    for what in ("agreement", "correct"):
        assert set(first["signal"][what]["256"]) >= {"base", "s0", "s1", "s2", "confsft", "STATE", "clock", "length curve"}
    end = str(c.PLAN["cap_test"])           # the right end of the curve is the accuracy itself
    assert abs(first["curve"]["all"]["STATE minus base"][end][0] - first["8-32k"]["STATE"]["accuracy_change"][0]) < 1e-9
    assert "signal" in second and any("brief" in name for name in first["8-32k"])
    os.chdir(here)


def main():
    chat.leave = lambda status=0: None
    failed = []
    wanted = sys.argv[1:]
    for name, test in [(n, t) for n, t in globals().items() if n.startswith("test_") and (not wanted or n in wanted)]:
        try:
            test()
            print(f"OK    {name}", flush=True)
        except (Exception, SystemExit):       # noqa: BLE001 -- the others still run
            import traceback
            traceback.print_exc()
            print(f"FAIL  {name}", flush=True)
            failed.append(name)
    shutil.rmtree(WORK, ignore_errors=True)
    if not failed and not wanted and code_tasks.sandbox_command is SANDBOX:
        chain.receipt("settle_tests.json")      # chains/settle.py starts nothing real without it
    print("ALL OK" if not failed else f"FAILED: {', '.join(failed)}")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
