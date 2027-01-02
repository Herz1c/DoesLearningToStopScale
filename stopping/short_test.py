"""Tests of "short chains, long tests" without a card and without the weights (a few minutes; run them on the GPU machine).

    python stopping/short_test.py [name ...]

Real tokenizer, a tiny random model of the same kind. The whole chain is not run here but by the smoke run.

The model runs on the processor. Fast kernels for the linear attention (flash-linear-attention, causal-conv1d) only know cards, and Transformers
takes them whenever they are installed; so they are hidden from this process. On the card they are held against the plain version by
short_check.py gradient.
"""

import os
from pathlib import Path
import shutil
import sys
import tempfile

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.modules.update({"fla": None, "causal_conv1d": None})        # before the first import of Transformers
WORK = Path(tempfile.mkdtemp(prefix="short_test_"))
os.environ.update(SMOKE="1", SHORT_MODEL=str(WORK / "tiny"), SETTLE_DEVICE="cpu", SHORT_ROOT=str(WORK / "runs"), SHORT_CKPT=str(WORK / "checkpoints"), HF_HUB_DISABLE_PROGRESS_BARS="1")
from chains.ci import make  # noqa: E402

make.hybrid(WORK / "tiny")
from stopping import short_common as s  # noqa: E402
from chains import short as chain  # noqa: E402
from evaluation import chat  # noqa: E402
from stopping import settle_common as c, short_again, short_bank, short_cap, short_generate, short_limit, short_penalty, short_public, short_report, short_settle, short_train, short_wide  # noqa: E402

TOK = c.tokenizer_of()
OPEN, CLOSE = chat.think_ids(TOK)
enc = lambda text: TOK.encode(text, add_special_tokens=False)  # noqa: E731


def test_apart():
    """This study's folders and model, whatever the shell of the other study has set."""
    assert c.ROOT == s.ROOT == WORK / "runs" and "samples" in c.PLAN and c.PLAN["caps"] == s.PLAN["caps"] and c.Stream is s.Stream
    code = "import os, sys; sys.path.insert(0, sys.argv[1]); from stopping import short_common as s; print(s.c.ROOT.as_posix(), s.CKPT.as_posix(), s.c.MODEL, s.c.MODEL_REVISION, s.PLAN['updates'])"
    import subprocess
    clean = {k: v for k, v in os.environ.items() if not k.startswith("SHORT_") and k != "SMOKE"}
    clean.update(SETTLE_ROOT="runs/settle", SETTLE_CKPT="checkpoints/settle", BASE_MODEL="Qwen/Qwen3-4B", ATTEMPT="2")
    said = subprocess.run([sys.executable, "-c", code, str(REPO)], capture_output=True, text=True, check=True, env=clean).stdout.split()
    assert said == ["runs/short", "checkpoints/short", "Qwen/Qwen3.5-4B", s.c.MODEL_REVISION or "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", "150"], said


def test_template():
    """This family's prompt opens the thinking itself; a cut reply is closed once and led into its answer."""
    prompt = chat.prompt_ids(TOK, [{"role": "user", "content": "What is 40 plus 2?"}])
    assert prompt[-2] == OPEN and TOK.decode(prompt[-1:]) == "\n" and CLOSE not in prompt
    closed = c.closing(TOK, enc("We add the numbers.\n\nWait, once more"), "newline", c.HEADER["math_boxed"])
    assert closed.count(CLOSE) == 1 and TOK.decode(closed).endswith("once more\n</think>\n\n**Final Answer**\n\\boxed{")
    assert chat.whole_reply(TOK, "It is so.\n</think>\n\n42").count("<think>") == 1
    assert s.ends(TOK)[0] == TOK.convert_tokens_to_ids("<|im_end|>") != s.ends(TOK)[1]
    assert c.places(TOK, enc("One line.\n\nNext. Wait, no"), 99)


def test_bands():
    low, mid, high = s.PLAN["edges"]
    assert [s.band_of(x) for x in (0, low - 1, low, mid, high - 1, high, 10 ** 6)] == ["<2k", "<2k", "2-8k", "8-32k", "8-32k", "32-100k", "32-100k"]


def reply(sample, tokens, finished=True):
    return {"sample": sample, "tokens": tokens, "finished": finished, "token_ids": [sample] * tokens}


def test_bank():
    own = [(reply(0, 9), True), (reply(1, 5), True), (reply(2, 2), True), (reply(3, 3), False)]
    row = short_bank.choose("q", own, [(reply(0, 1), False), (reply(1, 4), True)])
    assert row["matched"] and row["reliable"] and len(row["target"]["B"]) == 5, "the third reply is short and right, but not among the first two"
    assert len(row["target"]["E"]) == 4 and row["target"]["A"] in (own[0][0]["token_ids"], own[1][0]["token_ids"]) and row["keep"] == row["target"]["A"]
    late = short_bank.choose("q", own[:3] + [(reply(3, 3, False), False)], [(reply(0, 1), True), (reply(1, 4), True)])
    assert not late["matched"] and late["target"] is None and late["keep"], "one reply cut by the limit: no target from this question"
    assert not short_bank.choose("q", own, [(reply(0, 1), False), (reply(1, 4), False)])["matched"], "no right brief reply"


def test_made_up():
    """The smoke run gets targets even if no reply ended; real runs never do."""
    capped = [(reply(k, 9 - k, False), False) for k in range(4)]
    rows = [short_bank.choose(f"q{k}", capped, capped[:2]) for k in range(5)]
    assert not any(r["matched"] for r in rows)
    short_bank.make_up(rows, {f"q{k}": capped for k in range(5)}, {f"q{k}": capped[:2] for k in range(5)})
    made = [r for r in rows if r["reliable"]]
    assert len(made) == 3 and len(made[0]["target"]["B"]) == 6 and len(made[0]["target"]["E"]) == 8 and sum(r["matched"] for r in rows) == 3
    source = (REPO / "stopping" / "short_bank.py").read_text(encoding="utf-8")
    assert source.count("make_up(rows, own, concise)") == 2 and "if c.SMOKE:\n        make_up(rows, own, concise)" in source


def bank_rows():
    prompt = [{"role": "user", "content": "What is 40 plus 2?"}]
    text = lambda n: enc("We add " * n + "\n</think>\n\nSo it is \\boxed{42}.<|im_end|>")  # noqa: E731
    return [{"id": f"q{k}", "prompt": prompt, "matched": k < 5, "reliable": k < 3, "target": {"A": text(30 + k), "B": text(6 + k), "E": text(4 + k)} if k < 5 else None, "keep": text(30 + k)} for k in range(8)]


def test_schedule():
    rows = bank_rows()
    plans = {arm: short_train.schedule(rows, arm, 0) for arm in short_train.SOURCE}
    assert {*short_train.SOURCE, "F"} == set(s.ARMS)
    assert all(len(p) == s.PLAN["updates"] for p in plans.values())
    order = {arm: [u["target"] for u in p] for arm, p in plans.items()}
    assert order["A"] == order["B"] == order["C"] == order["C2"] == order["E"], "the same questions in the same order"
    assert {q for u in order["D"] for q in u} <= {"q0", "q1", "q2"} and {q for u in order["A"] for q in u} <= {f"q{k}" for k in range(5)}
    assert not any(u["keep"] for a in "ABE" for u in plans[a]) and all(u["keep"] == u["target"] for u in plans["C"])
    extra = lambda arm: [u["keep"][s.PLAN["group"]:] for u in plans[arm]]  # noqa: E731
    assert extra("C2") == extra("D") and {q for e in extra("D") for q in e} <= {f"q{k}" for k in range(3, 8)}
    found = short_train.sequences(rows, "E", TOK)
    assert ("q0", "keep") not in found and TOK.decode(found["q0", "target"][0]).endswith("\\boxed{42}.<|im_end|>") and found["q0", "target"][0].count(CLOSE) == 1
    assert len(short_train.sequences(rows, "D", TOK)) == 5 + 8


def test_losses():
    import torch
    rows = bank_rows()
    found = short_train.sequences(rows, "C", TOK)
    model = short_train.base_train.new_model(c.MODEL, "cpu")
    ids, start = found["q1", "target"]
    ids = torch.tensor([ids])
    labels = ids.clone()
    labels[0, :start] = -100
    whole = model(input_ids=ids, labels=labels)
    whole.loss.backward()
    theirs = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad()
    ours = short_train.trace_loss(model, ids, start, 1.0)[0]
    assert abs(ours - whole.loss.item()) < 0.05, (ours, whole.loss.item())
    if theirs:
        assert any("in_proj_qkv" in n for n in theirs) and any("mlp" in n for n in theirs) and any("q_proj" in n for n in theirs), "a kind of layer is not trained"
    near = [torch.nn.functional.cosine_similarity(theirs[n].flatten().float(), p.grad.flatten().float(), dim=0).item() for n, p in model.named_parameters() if n in theirs and theirs[n].norm() > 0]
    assert near and min(near) > 0.9, min(near)
    model.zero_grad()
    assert abs(short_train.keep_loss(model, ids, start, 1.0)) < 1e-6, "a fresh adapter changes nothing"
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_B" in n:
                p.normal_(0, 0.05)
    with torch.no_grad(), model.disable_adapter():
        q = torch.log_softmax(model(input_ids=ids).logits[0, start - 1:-1].float(), -1)
    with torch.no_grad():
        p = torch.log_softmax(model(input_ids=ids).logits[0, start - 1:-1].float(), -1)
    straight = (q.exp() * (q - p)).sum(-1).mean().item()
    assert straight > 0 and abs(short_train.keep_loss(model, ids, start, 1.0) - straight) < 0.1 * straight + 1e-4


def test_alike():
    """The check of the kernels' gradients lets rounding pass and nothing else."""
    import torch
    from stopping.short_check import alike, faulty
    torch.manual_seed(0)
    plain = {f"layers.{k}.{kind}.lora_{x}.default.weight": torch.randn(50, 40) for k in (0, 1) for kind in ("a.in_proj_qkv", "b.q_proj") for x in "AB"}
    near = alike({n: g * 1.02 + 0.02 * torch.randn_like(g) for n, g in plain.items()}, plain)
    assert set(near) == {"all", "in_proj_qkv", "q_proj"} and min(near.values()) > 0.99
    wrong = alike({n: -g if "in_proj_qkv" in n else g for n, g in plain.items()}, plain)
    assert wrong["in_proj_qkv"] < 0 and wrong["q_proj"] > 0.99 and set(faulty(wrong, near)) == {"all", "in_proj_qkv"} and not faulty(near, near)


def test_faulty():
    from stopping.short_check import faulty
    assert not faulty({"all": 0.97, "x": 0.955}, {"all": 0.98, "x": 0.97}), "as rounding goes"
    assert faulty({"all": 0.97, "x": 0.94}, {"all": 0.98, "x": 0.97}) == ["x"] and faulty({"x": 0.89}, {"x": 0.89}) == ["x"] and faulty({"x": float("nan")}, {"x": 0.99}) == ["x"]


def test_restart():
    """Stopped after two updates and started again: the same adapter as without the stop. Then merged, and named by what made it."""
    import torch
    rows, plan = bank_rows(), None
    plan, found = short_train.schedule(rows, "D", 0), short_train.sequences(rows, "D", TOK)
    through, _ = short_train.train(plan, found, s.CKPT / "one", 0, "x")
    short_train.train(plan, found, s.CKPT / "two", 0, "x", stop_after=2)
    again, _ = short_train.train(plan, found, s.CKPT / "two", 0, "x")
    for (n, a), (_, b) in zip(through.named_parameters(), again.named_parameters()):
        assert not a.requires_grad or torch.equal(a, b), n
    assert any(a.abs().sum() > 0 for n, a in through.named_parameters() if "lora_B" in n), "nothing was learned"
    try:
        short_train.train(plan, found, s.CKPT / "two", 0, "y")
        raise AssertionError("a state of other data was taken")
    except SystemExit:
        pass
    short_train.finish(again, s.CKPT / "two", found, "x", arm="D", seed=0)
    assert c.model_identity(s.CKPT / "two" / "merged") == ["trained", "x"] and not (s.CKPT / "two" / "state.pt").exists()
    from transformers import AutoConfig
    assert AutoConfig.from_pretrained(s.CKPT / "two" / "merged").architectures == ["Qwen3_5ForCausalLM"] and chat.engine_options(str(s.CKPT / "two" / "merged")) == {}


def graded(tokens, correct, finished=True):
    return [{"tokens": t, "thinking_tokens": t - 5, "correct": bool(k), "finished": finished} for t, k in zip(tokens, correct)]


def test_rules():
    loop, fine = graded([2500] * 2, [0, 0], False), graded([100] * 2, [1, 1])
    assert short_report.choose_sampling({"a": loop, "b": fine}, {"a": fine, "b": fine})[0] == "penalty"
    assert short_report.choose_sampling({"a": loop, "b": fine}, {"a": loop, "b": fine})[0] == "plain", "the penalty did not help"
    assert short_report.choose_sampling({"a": fine, "b": fine}, {"a": fine, "b": fine})[0] == "plain", "no loops, no penalty"
    small, large = s.PLAN["caps_train"]
    some = {k: graded([small if k < 4 else small + 1] * 2, [1, 1]) for k in range(10)}
    assert short_report.choose_limit(some)[0] == small and short_report.choose_limit({k: some[k] for k in range(1, 10)})[0] == large
    late = short_report.tags({"q": graded([s.PLAN["late"] + 100, 50], [1, 0]), "r": graded([s.PLAN["late"] + 100, 50], [1, 1])}, {"q": "math", "r": "math"})
    assert late["q"]["late"] and not late["r"]["late"]


def test_verdict():
    base = {q: graded([1000, 1000], [1, 1]) for q in range(40)}
    row = short_report.versus({q: graded([600, 600], [1, q > 3]) for q in range(40)}, base, list(range(40)))
    assert row["saved"][0] == 40 and row["accuracy"][0] == -5 and row["accuracy"][1] < -5 < row["accuracy"][2] <= 0
    make_row = lambda saved, accuracy, lead: {"long": {"questions": 99, "saved": saved, "accuracy": accuracy}, "long math": {"questions": 50, "saved": saved, "accuracy": accuracy}, "lead": lead}  # noqa: E731
    brief = make_row([5, 1, 9], [-1, -3, 1], 0)
    good = make_row([25, 20, 30], [-1, -4, 2], 2)
    assert short_report.goes_on(good, brief) == "goes on"
    assert "little" in short_report.goes_on(make_row([9, 5, 12], [0, -2, 2], 2), brief) and "much" in short_report.goes_on(make_row([25, 20, 30], [-4, -7, -1], 2), brief)
    assert "much" in short_report.goes_on(make_row([25, 20, 30], [-2, -9, 5], 2), brief) and "limit" in short_report.goes_on(make_row([25, 20, 30], [-1, -4, 2], -1), brief)
    assert "brief" in short_report.goes_on(good, make_row([30, 25, 35], [0, -2, 2], 3)) and "few" in short_report.goes_on({**good, "long math": {**good["long math"], "questions": 0}}, brief)
    assert short_report.limit_at([(100, 0.2), (300, 0.6)], 200) == 0.4 and short_report.limit_at([(300, 0.6), (100, 0.2)], 900) == 0.6


def test_penalty():
    row = lambda saved, accuracy, math=None: {"long": {"questions": 99, "saved": saved, "accuracy": accuracy}, "long math": {"questions": 50, "saved": saved, "accuracy": math or accuracy}}  # noqa: E731
    assert short_penalty.holds(row([10, 1, 20], [-3, -8, 2])) == "holds", "the limits themselves pass"
    assert "little" in short_penalty.holds(row([9.9, 5, 15], [1, 0, 2])) and "little" in short_penalty.holds(row([12, -1, 20], [1, 0, 2]))
    assert all("much" in short_penalty.holds(row([20, 15, 25], *x)) for x in (([-3.1, -5, 0],), ([-2, -8.1, 3],), ([0, -2, 2], [-3.1, -5, 0])))
    assert "few" in short_penalty.holds({**row([20, 15, 25], [0, -1, 1]), "long math": None})
    reply_ = lambda correct, knows, finished=True, closes=1: {"correct": correct, "knows": knows, "finished": finished, "closes": closes}  # noqa: E731
    rows = [reply_(False, True), reply_(False, True, closes=2), reply_(False, True, False), reply_(False, False), reply_(True, True)]
    seen = short_penalty.without_format({"c": rows, "m": rows}, {"c": {"domain": "choice"}, "m": {"domain": "math"}})
    assert [r["correct"] for r in seen["c"]] == [True, False, False, False, True] and seen["m"] == rows and not rows[0]["correct"]


def test_penalty_arms():
    """Only the arms that went on; the penalty in every reply; the same questions as the first round, other seeds."""
    c.write_rows(s.ROOT / "first.json", [{"goes_on": ["E", "B"]}])
    chain.right_arms()
    for went in ([], ["B"], ["A", "B"]):
        c.write_rows(s.ROOT / "first.json", [{"goes_on": went}])
        try:
            chain.right_arms()
        except SystemExit:
            continue
        raise AssertionError(went)
    (s.ROOT / "first.json").unlink()
    at = lambda job: {a: b for a, b in zip(job.command, job.command[1:]) if a.startswith("--")}  # noqa: E731
    made = {j.name: at(j) for j in chain.jobs() if j.command[0].endswith("short_generate.py")}
    mine = {n: x for n, x in made.items() if n.startswith("penalty.")}
    assert set(mine) == {"penalty.base", "penalty.B", "penalty.E"} and {x["--sampling"] for x in mine.values()} == {"penalty"}
    assert {x["--data"] for x in mine.values()} == {made["base"]["--data"]} and not {x["--purpose"] for x in mine.values()} & {x["--purpose"] for n, x in made.items() if n not in mine}
    assert all(mine[f"penalty.{a}"]["--model"] == made[a]["--model"] for a in "BE") and "--model" not in mine["penalty.base"]
    assert s.sampling("penalty", TOK) == {**s.sampling("plain", TOK), "presence_penalty": 1.5}


def test_lead():
    """The fixed limits as a line between points: an arm on it has no lead, one above it has one, and the interval says how sure that is."""
    rows = lambda tokens, right: {q: graded([tokens + 10 * (q % 3)] * 4, [1] * right + [0] * (4 - right)) for q in range(60)}  # noqa: E731
    points, ids = [rows(1000, 1), rows(2000, 2), rows(3000, 4)], list(range(60))
    assert short_limit.lead(rows(1500, 3), points, ids) == [37.5, 37.5, 37.5] and short_limit.lead(rows(2000, 2), points, ids)[0] == 0
    assert short_limit.lead(rows(2500, 2), points, ids)[0] == -25 and short_limit.lead(rows(1000, 1), points[::-1], ids)[0] == 0 and short_limit.lead({}, points, []) is None
    mixed = {q: graded([1500] * 4, [1] * 4 if q % 2 else [0] * 4) for q in ids}
    low, high = short_limit.lead(mixed, points, ids)[1:]
    assert low < 12.5 < high and high - low > 15
    assert [short_limit.word(x) for x in ([1, 0.1, 2], [-1, -2, -0.1], [1, -0.1, 2], None)] == ["better", "worse", "undecided", "nothing to compare"]


def test_limit_cut():
    """A limit touches only the replies that think longer, and only those asked for."""
    path = WORK / "cut" / "base.jsonl"
    one, two = short_limit.LIMITS[:2]
    c.write_rows(short_limit.limit_path(path), [{"id": "q", "sample": 2, "cap": one, "tokens": one + 9, "correct": False}])
    row = lambda sample, **more: {"id": "q", "sample": sample, "tokens": one + 50, "thinking_tokens": one + 40, "knows": True, "correct": False, "finished": True, "closes": 1, **more}  # noqa: E731
    table = short_limit.known({"q": [row(2), row(3), row(4, closes=2), row(5, finished=False)]})
    assert [r["correct"] for r in table["q"]] == [True, True, False, False] and not any(r["right_format"] for r in table["q"])
    cut = short_limit.cut(table, path)
    assert [r["tokens"] for r in cut[one]["q"]] == [one + 9, one + 50, one + 50, one + 50] and cut[two]["q"] == table["q"] and not cut[one]["q"][0]["correct"]


def test_again_rules():
    row = lambda saved, accuracy, math=None, n=99: {"long": {"questions": n, "saved": saved, "accuracy": accuracy}, "long math": {"questions": n, "saved": saved, "accuracy": math or accuracy}}  # noqa: E731
    good = row([25, 20, 30], [-1, -3, 1])
    assert short_again.repeats([good] * 3, good) == "repeats"
    assert "little" in short_again.repeats([good, good, row([9, 5, 13], [0, -1, 1])], good) and "little" in short_again.repeats([good, row([12, -1, 20], [0, -1, 1])], good)
    for seeds, pooled in (([good, row([25, 20, 30], [-4.1, -7, -1])], good), ([good], row([25, 20, 30], [-2.1, -3, 0])), ([good], row([25, 20, 30], [-1, -4.1, 2])), ([good], row([25, 20, 30], [0, -1, 1], [-2.1, -4, 0]))):
        assert "much" in short_again.repeats(seeds, pooled), pooled
    assert "few" in short_again.repeats([good], row([25, 20, 30], [0, -1, 1], n=s.PLAN["min_long"] - 1)) and "few" in short_again.repeats([{**good, "long": None}], good)
    assert short_again.carries({"saved": [10, 1, 20], "accuracy": [-3, -8, 1]}) == "holds" and short_again.carries({"saved": [9, 1, 20], "accuracy": [0, -1, 1]}) == "does not hold"
    assert short_again.carries({"saved": [20, 1, 30], "accuracy": [-3.1, -5, 1]}) == "does not hold" and short_again.carries(None) == "nothing to compare"


def test_again_questions():
    """New questions: none of the first round, none twice, each group counted apart; programs are not among the long ones the rule rests on."""
    from stopping import settle_lists as lists
    from stopping.long_tasks import MATH_SUFFIX, user
    text = lambda tag, k: " ".join(f"{tag}{k}w{n}" for n in range(12))  # noqa: E731
    make_ = lambda tag, count, part: [{"prompt": user(text(tag, k) + MATH_SUFFIX), "answer": "42", "task": "math_boxed", "source": "x", "part": part} for k in range(count)]  # noqa: E731
    used = {"prompt": user(text("m", 0) + " told anew")}
    c.write_rows(WORK / "used.jsonl", [used])
    drop = lists.overlap([WORK / "used.jsonl"])
    built = {"math": make_("m", 9, "dm") + make_("m", 3, "dm"), "gsm8k": make_("m", 2, "gsm8k") + make_("g", 6, "gsm8k")}
    rows = short_again.choose(built, drop, {c.question_id("math", make_("m", 2, "dm")[1]["prompt"])}, {"math": 7, "gsm8k": 5})
    said = [lists.question_text(r).split("w")[0] for r in rows]
    assert sorted(said[:7]) == [f"m{k}" for k in range(2, 9)] and len(said) == 12 == len(set(said)) and {x[0] for x in said[7:]} == {"g"} and {r["domain"] for r in rows} == {"math"}
    try:
        short_again.choose(built, drop, set(), {"math": 11, "gsm8k": 5})
        raise AssertionError("too few questions were taken for enough")
    except SystemExit:
        pass
    questions = {"a": {"domain": "math", "part": "dm_5"}, "b": {"domain": "math", "part": "gsm8k"}, "c": {"domain": "code", "part": "cf"}, "d": {"domain": "choice", "part": "medqa"}}
    parts = short_again.parts_of(questions, {"a": "8-32k", "b": "<2k", "c": "32-100k", "d": "8-32k"})
    assert parts["long"] == ["a", "d"] and parts["long math"] == ["a"] and parts["easy"] == parts["<2k"] == ["b"] and parts["programs"] == parts["long programs"] == ["c"] and parts["all but programs"] == ["a", "b", "d"]


def test_again_jobs():
    """Every seed has its own training and replies; the limit is applied to the replies that are compared, not to those that only give the length."""
    at = lambda job: {a: b for a, b in zip(job.command, job.command[1:]) if a.startswith("--")}  # noqa: E731
    made = {j.name: j for j in chain.jobs()}
    models = [at(made[f"again.E{k}"])["--model"] for k in short_again.SEEDS]
    assert models[0] == at(made["E"])["--model"] and len(set(models)) == len(models) and "--model" not in at(made["again.base"])
    for k in short_again.SEEDS[1:]:
        train = made[f"again.train{k}"]
        assert at(train)["--arm"] == "E" and at(train)["--seed"] == str(k) and Path(at(made[f"again.E{k}"])["--model"]).parent == Path(at(train)["--out"]) != s.CKPT / "E" and train.name in made[f"again.E{k}"].needs
    assert {at(j)["--sampling"] for n, j in made.items() if n.startswith("again.") and "--sampling" in at(j)} == {"penalty"}
    assert int(at(made["again.limit"])["--first"]) == short_again.BAND and int(at(made["again.base"])["--samples"]) == short_again.BAND + short_again.JUDGED
    assert all(chain.results(j) for n, j in made.items() if n.startswith(("again", "limit")))
    c.write_rows(s.ROOT / "limit.json", [{"verdict": "undecided"}])
    chain.allowed()
    c.write_rows(s.ROOT / "limit.json", [{"verdict": "worse"}])
    try:
        chain.allowed()
        raise AssertionError("repeated although it is worse than a limit")
    except SystemExit:
        (s.ROOT / "limit.json").unlink()


def test_public_answers():
    """The option a reply names, in the form asked for or another; what the benchmark counts stays apart."""
    said = {"Answer: B": "B", "Final answer: B": "B", "**Answer:** $C$": "C", "The correct answer is **(D)**.": "D", "Answer: \\boxed{\\text{J}}": "J", "So it is \\boxed{E}.": "E", "Because.\n\n(F)": "F",
            "Answer: B\nNo.\nAnswer: A": "A", "The answer is a number": None, "The answer is A proton": None, "Answer: Iron": None, "Nothing": None}
    assert {k: short_public.stated(k, "ABCDEFGHIJ") for k in said} == said
    q = {"grader": "choice", "answer": "B", "letters": "ABCD"}
    math = {"grader": "math", "answer": "\\frac{1}{2}"}
    made = short_public.verdicts([(q, "Answer: B"), (q, "Final answer: B"), (q, "Answer: C"), (math, "So \\boxed{0.5}."), (math, "It is one half."), ({"grader": "code", "id": "x"}, "no program")], 1)
    assert [x[:2] for x in made] == [(True, True), (True, False), (False, False), (True, True), (False, False), (False, False)], made


def test_public_programs():
    """A program out of time or without a verdict runs once more, alone; the others do not."""
    calls, before = [], short_public.reference.run_code

    def run(items, tests, workers):
        calls.append(([x[0] for x in items], workers))
        return {k: (True, None) if len(calls) > 1 or k % 3 == 0 else (None, "sandbox: no verdict") if k % 3 == 1 else (False, "test 3: time limit" if k != 5 else "test 0: wrong answer") for k, _, _ in items}
    short_public.reference.run_code = run
    try:
        found = short_public.run_programs([(k, "q", "") for k in range(7)], None, 4)
    finally:
        short_public.reference.run_code = before
    assert calls == [([0, 1, 2, 3, 4, 5, 6], 4), ([1, 2], 2), ([4], 1)] and [k for k, v in found.items() if not v[0]] == [5]


def test_public_rule():
    row = lambda saved, accuracy: {"saved": saved, "accuracy": accuracy}  # noqa: E731
    level, close = short_public.level, lambda a, b: abs(a - b) < 0.1  # noqa: E731
    saved, accuracy = short_public.theirs(short_public.GROUPS["mathematics"])
    assert close(saved, 26.5) and close(accuracy, -1.98) and close(short_public.theirs(("ifbench",))[0], 46.4)
    assert level(row([22, 15, 29], [-2.9, -5.9, 0]), (26.5, -2)) == "on their level"
    assert level(row([21, 15, 29], [0, -1, 1]), (26.5, -2)) == "saves too little" == level(row([22, -1, 45], [0, -1, 1]), (26.5, -2))
    assert level(row([30, 15, 39], [-3.1, -5, 0]), (26.5, -2)) == "loses too much" == level(row([30, 15, 39], [-2.1, -4, 0]), (20, 0)) == level(row([30, 15, 39], [-1, -6.1, 3]), (26.5, -2))
    assert level(row([1, 0, 2], [-9, -12, -6]), (20, 0)) == "saves too little and loses too much"
    rows = lambda *t: [{"tokens": x, "correct": True} for x in t]  # noqa: E731
    assert close(short_public.matched({"a": rows(50), "b": rows(200, 200)}, {"a": rows(100), "b": rows(1600)}, ["a", "b"]), 75)
    one = {"tokens": 9, "thinking_tokens": 5, "knows": True, "finished": True, "closes": 2, "benchmark": True}
    seen = {name: table["q"][0] for name, table in short_public.views({"q": [one]}).items()}
    assert [(x["tokens"], x["correct"]) for x in (seen["thinking"], seen["whole"], seen["benchmark"])] == [(5, False), (9, False), (5, True)]


def test_public_questions():
    """The common first sentence of a set is no overlap; a question like a training question is left out; what the graders need is kept."""
    make_ = lambda name, grader, text: {"set": name, "id": f"{name}-1", "grader": grader, "answer": "7", "messages": [{"role": "user", "content": text}], "seed_index": 3}  # noqa: E731
    sets = [make_("aime26", "math", short_public.reference.MATH_PROMPT.format(note="", problem="Find the one.\n\nThen stop.")), make_("ifbench", "ifbench", "Write.\n\nMore."), make_("livecodebench", "code", "Used")]
    assert [short_public.bare(q) for q in sets] == ["Find the one.\n\nThen stop.", "Write.\n\nMore.", "Used"]
    kept, lost = short_public.rows_of(sets, lambda text: text == "Used")
    assert lost == {"livecodebench": 1} and [(r["id"], r["domain"], r["set"], r["answer"]) for r in kept] == [("aime26-1", "math", "aime26", "7"), ("ifbench-1", "choice", "ifbench", "7")]
    assert all(r["prompt"] and "messages" not in r for r in kept)
    assert sorted(n for sets_, _, _ in short_public.LISTS.values() for n in sets_) == sorted(short_public.SETS) == sorted(short_public.THEIRS) == sorted(n for g in short_public.GROUPS.values() for n in g)


def test_public_jobs():
    """Base and seeds meet the same settings; every seed is its own model; every reply is graded with its own questions."""
    at = lambda job: {a: b for a, b in zip(job.command, job.command[1:]) if a.startswith("--")}  # noqa: E731
    made = {j.name: j for j in chain.jobs()}
    for name in short_public.LISTS:
        jobs_ = [at(made[f"public.{name}.{m}"]) for m in short_public.MODELS]
        assert {(j["--data"], j["--cap"], j["--sampling"]) for j in jobs_} == {(str(short_public.pool(name)), "test", "penalty")}
        assert "--model" not in jobs_[0] and [j["--model"] for j in jobs_[1:]] == [str(short_again.merged(k)) for k in short_again.SEEDS]
        for m, j in zip(short_public.MODELS, jobs_):
            graded = made[f"public.{name}.{m}.grades"]
            assert at(graded)["--replies"] == j["--out"] and at(graded)["--data"] == j["--data"] and str(chain.results(graded)[0]) == j["--out"][:-6] + ".grades.jsonl"
    assert all(chain.results(j) for n, j in made.items() if n.startswith("public")) and "public.questions" in chain.runner.ONLINE


def test_wide_instructions():
    """Every rule on a reply that follows it and on one that nearly does."""
    w, count = short_wide, lambda n: " ".join(["word"] * n)  # noqa: E731
    line = lambda n: count(n) + "."  # noqa: E731
    said = {"no_digits": ({}, "There are two of them.", "There are 2 of them."), "table": ({}, "| a | b |\n| --- | --- |\n| c | d |", "a, b"), "end_question": ({}, "It is so. Do you agree?", "Do you? It is so."),
            "lines": ({"n": 2, "m": 3}, "one two three\n\nfour five - six.", "one two three\nfour five"), "labelled": ({"n": 2}, "First: a thing\n**Second:** another", "First: a thing\nanother"),
            "counted": ({"n": 2}, f"{line(5)} (5)\n\n{line(7)} **(7)**", f"{line(5)} (5)\n\n{line(7)} (8)"), "longest_word": ({"n": 7}, "A well-known letters it's", "Alphabet"),
            "longest_sentence": ({"n": 4}, "One two three four. Five! (Six seven?)", "One two three four five. Six. Seven."), "different_starts": ({}, "One is. Two is! Three is? **Four** is.", "One is. Two is. Three is. one was."),
            "total_line": ({}, "It is. It was! Was it?\n\n**Sentences: 3**", "It is. It was! Was it?\nSentences: 4"), "same_paragraphs": ({"n": 2}, "It is. So.\n\nIt was. Then.", "It is. So.\n\nIt was."),
            "alternate": ({}, "one is\nTWO IS 2\nthree\nFOUR", "one is\nTwo is\nthree\nFOUR"), "letter_start": ({"n": "b"}, "A cab, *not* above.", "A cab (but not) here."),
            "one_comma": ({}, "Yes, it is. No, it was! So, then?", "Yes, it is. No it was. So, then.")}
    assert set(said) == set(w.TEXT) == {k for many in w.TAUGHT + w.HELD for k in many} and not {k for x in w.TAUGHT for k in x} & {k for x in w.HELD for k in x}
    for kind, (numbers, right, wrong) in said.items():
        assert (w.follows_one({"kind": kind, **numbers}, right), w.follows_one({"kind": kind, **numbers}, wrong)) == (True, False), kind
        assert w.follows_one({"kind": kind, **{k: 3 for k in w.NUMBERS.get(kind, {}) if kind != "letter_start"}, **({"n": "b"} if kind == "letter_start" else {})}, "") in (True, False)
    assert not w.follows([{"kind": "no_digits"}], "Yes.") and w.follows([{"kind": "no_digits"}], count(20))
    import random
    rows = w.instructed([f"Task {k}" for k in range(60)], w.TAUGHT, 50, random.Random(0))
    assert len(rows) == 50 and not any("{" in r["prompt"][0]["content"] for r in rows) and all(r["prompt"][0]["content"].startswith(r["told"] + "\n\n") for r in rows)
    made = w.verdicts([({"task": "options", "answer": "J"}, "Final answer: J"), ({"task": "options", "answer": "J"}, "Final answer: I"), ({"task": "math_boxed", "answer": "0.5"}, "\\boxed{1/2}"),
                       ({"task": "instruction", "answer": [{"kind": "no_digits"}, {"kind": "table"}]}, count(20)), ({"task": "code_io"}, "none")])
    assert made == [(True, None), (False, None), (True, None), (False, "missed table"), (False, "no program")], made


def test_wide_questions():
    """What all questions of a kind share is no overlap; nothing used before, told twice or on both lists."""
    import random
    w, tell = short_wide, lambda k: " ".join(f"q{k}w{n}" for n in range(12))  # noqa: E731
    sizes, (w.TEST, w.TRAIN) = (w.TEST, w.TRAIN), (4, 6)
    try:
        tasks = [tell(k) for k in range(30)]
        built = {"test": w.instructed([*tasks[:8], tasks[0] + " again"], [("total_line", "letter_start")], 9, random.Random(0)), "train": w.instructed(tasks[6:], w.TAUGHT, 20, random.Random(1))}
        found, seen = w.split("instructions", built, lambda text: text == tasks[1], set(), [{"prompt": tasks[2]}])
        told = {k: [r["prompt"][0]["content"].split("\n\n")[0] for r in rows] for k, rows in found.items()}
        assert len(told["test"]) == 4 and len(told["train"]) == 6 and not set(told["test"]) & set(told["train"]) and not {tasks[1], tasks[2]} & set(told["test"] + told["train"])
        assert all(r["kind"] == "instructions" and r["domain"] == "choice" and r["answer"] and "told" not in r for rows in found.values() for r in rows) and len(seen) == 11
    finally:
        w.TEST, w.TRAIN = sizes
    rows = [{"question": tell(f"{d[:3]}{k}"), "options": ["x"] * 10, "answer_letter": "J", "discipline": d} for d in w.SHARES for k in range(9)]
    made = w.knowledge(rows, 38, random.Random(0))
    assert len(made) == 38 and sum(r["part"] == "Science" for r in made) == 8 and "J. x" in made[0]["prompt"][0]["content"] and len({r["told"] for r in made}) == 38
    assert len(w.knowledge(rows, 999, random.Random(0))) == 9 * len(w.SHARES)


def test_wide_target():
    """The shortest right reply, and only if it is not the only right one."""
    w, before = short_wide, short_wide.NEED
    answer = lambda tokens, right, closes=1, done=True: ({"tokens": tokens, "sample": tokens, "token_ids": [tokens]}, {"knows": right, "finished": done, "closes": closes})  # noqa: E731
    try:
        w.NEED = 2
        assert w.target([answer(5, False), answer(9, True), answer(7, True), answer(6, True, 2), answer(4, True, 1, False)]) == [7]
        assert w.target([answer(5, False), answer(9, True), answer(6, True, 2)]) is None
    finally:
        w.NEED = before
    rows = [{"id": f"{k}{n}", "kind": k} for k in w.KINDS for n in range(5)]
    plan = w.schedule(rows, 0)
    assert len(plan) == w.UPDATES and all([q[:-1] for q in u["target"]] == [k for k in w.KINDS for _ in range(w.EACH)] and not u["keep"] for u in plan)
    assert plan == w.schedule(rows, 0) != w.schedule(rows, 1)


def test_wide_rule():
    w = short_wide
    row = lambda saved, accuracy=(0, -2, 2), low=1: {"saved": [saved, low, 90], "accuracy": list(accuracy)}  # noqa: E731
    fine = [row(1)] * 4
    assert w.holds(row(25), row(20), row(9), fine) == "holds" and w.holds(row(24), row(20), row(9), fine) == "not clearly shorter than E" == w.holds(row(40), row(20), row(9, low=-1), fine)
    for bad in (w.holds(row(40, (-2.1, -3, 0)), row(20), row(9), fine), w.holds(row(40, (-1, -4.1, 1)), row(20), row(9), fine), w.holds(row(40), row(20), row(9), [*fine[:3], row(50, (-6.1, -11, 1))])):
        assert bad == "loses too much"
    mean = {"W": row(30), "W2": row(40)}
    assert w.choose({"W": "holds", "W2": "holds"}, mean) == "W2" and w.choose({"W": "holds", "W2": "loses too much"}, mean) == "W" and w.choose({"W": "x", "W2": "x"}, mean) is None
    level, old = dict.fromkeys("abcd", "saves too little"), dict.fromkeys("abcd", 20)
    assert w.onward(level, {**old, "a": 21, "b": 21, "c": 21}, old) == "the new arm" and w.onward(level, {**old, "a": 21, "b": 21}, old) == "E" == w.onward({**level, "a": "loses too much"}, dict.fromkeys("abcd", 50), old)
    rows = lambda tokens, right: [{"tokens": tokens, "correct": right}]  # noqa: E731
    found = w.even({"a": rows(50, True), "b": rows(900, False)}, {"a": rows(100, False), "b": rows(1000, False)}, [["a"], ["b"]])
    assert found == {"saved": [30.0, 30.0, 30.0], "accuracy": [50.0, 50.0, 50.0]}, found


def test_wide_jobs():
    """W2's replies are W's own, with the same request and limit as the base's; the test meets every model alike; the last stage takes the chosen arm."""
    import json
    at, w = lambda job: {a: b for a, b in zip(job.command, job.command[1:] + [""]) if a.startswith("--")}, short_wide  # noqa: E731
    made = {j.name: j for j in chain.jobs()}
    one, two = (at(made[f"wide.brief{k}"]) for k in (1, 2))
    assert all({"--short", "--concise"} <= set(x) and x["--sampling"] == "penalty" for x in (one, two)) and "--model" not in one and two["--model"] == str(w.ARMS["W"]) and one["--samples"] == two["--samples"]
    assert "--short" not in at(made["wide.plain"]) and w.ARMS["E"] == short_again.merged(0) and not any("--concise" in at(made[f"wide.test.{n}"]) for n in ("base", *w.ARMS))
    tests = [at(made[f"wide.test.{n}"]) for n in ("base", *w.ARMS)]
    assert len({(x["--data"], x["--cap"], x["--sampling"], x["--purpose"]) for x in tests}) == 1 and [x.get("--model") for x in tests] == [None, *map(str, w.ARMS.values())]
    assert all(chain.results(j) for n, j in made.items() if n.startswith(("wide", "meet")) and "train" not in n) and "wide.sources" in chain.runner.ONLINE
    for name, (_, _, of_seed) in short_public.LISTS.items():
        for k in short_again.SEEDS:
            x = at(made[f"meet.{name}.{k}"])
            assert (x["--chosen"], x["--samples"], x["--data"]) == (str(k), str(of_seed), str(short_public.pool(name))) and at(made[f"meet.{name}.{k}.grades"])["--replies"] == x["--out"]
    calls, limit, before = [], s.PLAN["cap_test"], (short_generate.main, sys.argv)
    short_generate.main = lambda: calls.append((sys.argv[1:], s.PLAN["cap_test"]))
    s.ROOT.mkdir(parents=True, exist_ok=True)
    try:
        for arm in ("W", None):
            (s.ROOT / "wide.json").write_text(json.dumps({"goes_on": arm}))
            try:
                w.replies(["--data", "x", "--chosen", "0"])
                w.replies(["--chosen", "1", "--samples", "2"])
                w.replies(["--short", "--concise"])
            except SystemExit as why:
                assert arm is None and "no arm" in str(why)
    finally:
        (short_generate.main, sys.argv), s.PLAN["cap_test"] = before, limit
        (s.ROOT / "wide.json").unlink()
    assert calls == [(["--data", "x", "--model", str(w.ARMS["W"])], limit), (["--samples", "2", "--model", str(s.CKPT / "chosen_s1" / "merged")], limit), (["--concise"], w.LIMIT)], calls


def test_shape():
    base = {"q": [{"knows": True, "finished": True, "closes": 1}] * 2}
    twice = {"q": [{"knows": True, "finished": True, "closes": 2, "tokens": 9, "thinking_tokens": 5}, {"knows": True, "finished": False, "closes": 0, "tokens": 9, "thinking_tokens": 9}]}
    assert short_report.shape(twice, base) == {"unfinished": 50.0, "twice": 50.0, "lenient": -50.0, "after": 2}


def test_once():
    """Arm F's reply in two requests: joined, counted whole, with one </think>; what ends without closing or at the limit is not asked again."""
    from types import SimpleNamespace as N
    end, asked, stored = s.ends(TOK)[0], [], {}
    said = {"q0": N(token_ids=[7, 8, CLOSE], finish_reason="stop", stop_reason=CLOSE), "q1": N(token_ids=[7, 8], finish_reason="stop", stop_reason=CLOSE),
            "q2": N(token_ids=[7, end], finish_reason="stop", stop_reason=end), "q3": N(token_ids=[7] * 9 + [CLOSE], finish_reason="stop", stop_reason=CLOSE),
            "q4": N(token_ids=[7] * 10, finish_reason="length", stop_reason=None)}

    class Engine:
        def run(self, jobs, done, label, total):
            for key, ids, settings in jobs:
                asked.append((label, key[0], ids, settings))
                done(key, said[key[0]] if label == "thinking" else N(token_ids=[5, end], finish_reason="stop", stop_reason=end))
            return 1, 1.0
    out = WORK / "once" / "F.jsonl"
    c.claim(out, test=1)
    a, rows = N(out=out, purpose="test"), [({"id": q}, 0) for q in said]
    for _ in range(2):          # the second time the thinking comes from the file
        short_generate.once(a, Engine(), rows, {q: [1, 2] for q in said}, s.sampling("plain", TOK), 10, CLOSE, lambda key, o: stored.__setitem__(key[0], (o.token_ids, o.finish_reason)))
    whole = ([7, 8, CLOSE, 5, end], "stop")
    assert stored == {"q0": whole, "q1": whole, "q2": ([7, end], "stop"), "q3": ([7] * 9 + [CLOSE], "length"), "q4": ([7] * 10, "length")}, stored
    assert [x[1] for x in asked] == ["q0", "q1", "q2", "q3", "q4", "q0", "q1", "q0", "q1"]
    assert asked[5][2] == [1, 2, 7, 8, CLOSE] and asked[5][3]["max_tokens"] == 7 and asked[5][3]["logit_bias"] == {CLOSE: -100.0} and CLOSE in asked[0][3]["stop_token_ids"] and CLOSE not in asked[5][3]["stop_token_ids"]


def test_settle_order():
    right = {"a": 8, "b": 0, "c": 2, "d": 6, "e": 7, "f": 4, "g": 1}
    found = short_settle.order(right, 8)
    assert set(found[:3]) == {"c", "d", "f"} and set(found[3:5]) == {"e", "g"} and set(found[5:]) == {"a", "b"} and found == short_settle.order(right, 8)
    assert s.PLAN["epochs"] and short_settle.settle_labels.FORM == s.ROOT / "form.json"


def test_answers():
    math, choice = {"task": "math_boxed", "answer": "0.5"}, {"task": "multiple_choice", "answer": "B"}
    assert short_cap.right(math, c.answer_of("math_boxed", "\\frac{1}{2}}$")) and not short_cap.right(math, c.answer_of("math_boxed", "2}"))
    assert short_cap.right(choice, c.answer_of("multiple_choice", " B")) and not short_cap.right(choice, "")


def test_jobs():
    listed = chain.jobs()
    assert all(chain.results(j) or j.command[0].endswith("short_train.py") for j in listed), "a job without a named result"
    assert all((REPO / j.command[0]).exists() for j in listed) and all(chain.runner.fingerprints(listed).values()) and chain.code_print() != chain.code_print(False)
    assert "flash-linear-attention" in chain.runner.libraries() and "vllm" in chain.runner.libraries()
    names = {n for j in listed for n, _ in chain.runner.files_of(j.command[0])}
    assert {"stopping/short_common.py", "stopping/settle_common.py", "stopping/train_long.py", "stopping/settle_generate.py", "stopping/settle_judge.py"} <= names, names


def main():
    failed, wanted = [], sys.argv[1:]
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
    if not failed and not wanted:
        chain.runner.receipt("short_tests.json")
    print("ALL OK" if not failed else f"FAILED: {', '.join(failed)}")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
