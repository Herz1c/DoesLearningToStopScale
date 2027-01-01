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
from stopping import settle_common as c, short_bank, short_cap, short_generate, short_penalty, short_report, short_settle, short_train  # noqa: E402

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
