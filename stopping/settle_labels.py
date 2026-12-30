"""Forced answers along a chain, and Settle's labels from them.

    python stopping/settle_labels.py where                                   # token before </think> (processor)
    python stopping/settle_labels.py form                                    # which forced form (card, minutes)
    python stopping/settle_labels.py read  --data L --replies R --out X      # answers at up to 40 boundaries (card)
    python stopping/settle_labels.py label --data L --out X                  # programs judged, labels (processor)
    python stopping/settle_labels.py fresh --data L --replies R --out X      # a full answer at the first "stop" (card)

read    X/reads.jsonl: per chain the boundaries, the forced answer at each, and the one at the chain's own end. The
        prefixes of one chain are asked for one after the other, so the engine's cache computes each token once.
label   X/labels.jsonl: per chain "cuts" and "y" (1 = stop: this and every later answer equals the last one).
        Programs count as equal when they pass exactly the same tests; one that passes none equals nothing, like an empty
        answer. Otherwise right or wrong plays no part. "right" and "right_end" say whether each forced answer is right, "open"
        and "open_end" whether it ended before it was complete, "zero_end" whether the last program passes no test: only
        the reports read these, never the training. "room": training keeps only boundaries below it (8,192 tokens with the prompt).
fresh   X/fresh.jsonl: replies in the usual form (thinking up to the first "stop" boundary, </think>, an answer in
        the model's own words), graded like any other by stopping/settle_grade.py. Only chains that have such a boundary:
        one without it has no early stop to describe. Describes the labels; trains nothing.
"""

import argparse
import collections
import hashlib
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation import chat  # noqa: E402
from stopping import settle_common as c  # noqa: E402

FORM, PLACES = c.ROOT / "form.json", c.ROOT / "form.places.jsonl"
JUDGE_BATCH = 600


def form():
    return json.loads(FORM.read_text())["form"]


# ---- before training -----------------------------------------------------------------------------------------

def probe_replies():
    """By question and sample, not as they happened to be finished: a restart or another number of cards changes nothing."""
    rows = [r for name in ("calibration", "replies") for r in c.read_rows(c.ROOT / "probe" / f"{name}.jsonl")]
    return [r for _, r in sorted(c.keyed(rows, "probe").items())]


def where():
    tokenizer, table, kinds = c.tokenizer_of(), collections.Counter(), collections.Counter()
    for r in probe_replies():
        if r["closed"]:
            before = tokenizer.convert_ids_to_tokens(r["token_ids"][max(0, r["thinking_tokens"] - 4):r["thinking_tokens"] - 1])
            text = "".join(before)
            newlines = len(text) - len(text.rstrip("Ċ"))
            kinds["one newline" if newlines == 1 else "two or more" if newlines else "no newline"] += 1
            table[before[-1] if before else "(nothing)"] += 1
    total = sum(kinds.values()) or 1
    source = "the earlier calibration" if c.read_rows(c.ROOT / "probe" / "calibration.jsonl") else "new replies, one per question: the calibration was missing"
    lines = [f"natural </think> in {total} base chains ({source}) follows:"]
    lines += [f"  {name:12} {100 * n / total:5.1f}%" for name, n in kinds.most_common()] + ["most common token before it:"]
    lines += [f"  {piece!r:14} {100 * n / total:5.1f}%" for piece, n in table.most_common(12)]
    (c.ROOT / "where.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def own_answer(task, text):
    """The answer a finished reply gives, in the shape of a forced one."""
    from evaluation.reference import boxed
    from stopping.answers import _ANY_FINAL
    text = text.split("</think>")[-1]
    if task == "math_boxed":
        return (boxed(text) or "").strip()
    found = _ANY_FINAL.findall(text.replace("**", ""))
    return c.answer_of(task, found[-1]) if found else ""


def choose_form(agree):
    """Registered: the form that agrees more often with the chain's own answer; the single newline below 2 points. Counted in
    whole answers: 323 against 313 of 500 are exactly 2 points, which a division would turn into a little less."""
    right = {name: sum(map(bool, values)) for name, values in agree.items()}
    places = max(1, len(agree["newline"]))
    return ("newline" if 100 * abs(right["as_is"] - right["newline"]) < 2 * places else max(right, key=right.get)), {n: 100 * v / places for n, v in right.items()}


def pick_ends(ends, wanted):
    """{chain: its paragraph ends} -> [(chain, end)]: three of every chain by chance, up to six where that is not enough."""
    mixed = {k: random.Random(f"form:{k}").sample(v, len(v)) for k, v in sorted(ends.items())}
    for most in (3, 4, 5, 6):
        found = [(k, cut) for k, v in mixed.items() for cut in v[:most]]
        if len(found) >= wanted:
            break
    return found


def run_form():
    tokenizer = c.tokenizer_of()
    questions = {r["id"]: r for r in c.read_rows(c.ROOT / "probe" / "questions.jsonl")}
    own, ends, replies = {}, {}, {f"{r['id']}:{r['sample']}": r for r in probe_replies()}
    for k, r in replies.items():
        q = questions[r["id"]]
        if not (r["closed"] and r["finished"]) or q["task"] == "code_io":
            continue
        own[k] = own_answer(q["task"], tokenizer.decode(r["token_ids"], skip_special_tokens=True))
        pieces = tokenizer.convert_ids_to_tokens(r["token_ids"])
        if own[k]:
            ends[k] = [cut for cut in c.places(tokenizer, r["token_ids"], c.thinking_end(r)) if cut >= 32 and pieces[cut - 1].endswith("ĊĊ")]
    chosen = [(k, questions[replies[k]["id"]], replies[k]["token_ids"][:cut]) for k, cut in pick_ends(ends, c.PLAN["form_places"])]
    if len(chosen) < c.PLAN["form_places"] and not c.SMOKE:
        raise SystemExit(f"only {len(chosen)} paragraph ends for the choice of the form, {c.PLAN['form_places']} are registered")
    chosen = random.Random("form").sample(chosen, min(c.PLAN["form_places"], len(chosen)))
    c.write_rows(PLACES, [{"id": q["id"], "sample": replies[k]["sample"], "cut": len(ids)} for k, q, ids in chosen])
    prompts = {q["id"]: chat.prompt_ids(tokenizer, q["prompt"]) for _, q, _ in chosen}
    jobs = [((n, name), prompts[q["id"]] + c.closing(tokenizer, ids, name, c.HEADER[q["task"]]), c.read_settings(q["task"]))
            for n, (_, q, ids) in enumerate(chosen) for name in ("as_is", "newline")]
    agree = {"as_is": [], "newline": []}

    def done(key, output):
        k, q, _ = chosen[key[0]]
        agree[key[1]].append(c.same_answer(q["task"], c.answer_of(q["task"], output.text), own[k]))
    c.Stream(max(len(j[1]) for j in jobs) + 32, 256).run(jobs, done, "forced forms", len(jobs))
    name, share = choose_form(agree)
    domains = dict(collections.Counter(q["task"] for _, q, _ in chosen))
    FORM.write_text(json.dumps({"form": name, "agreement": share, "places": len(chosen), "tasks": domains}, indent=1))
    print(f"{len(chosen)} paragraph ends ({domains}; programs are left out, a short read-out is no program); agreement with the chain's own answer: as it stands {share['as_is']:.1f}%, "
          f"single newline {share['newline']:.1f}% -> {name}")


# ---- along the chains ----------------------------------------------------------------------------------------

def read(a):
    tokenizer, name = c.tokenizer_of(), form()
    questions = {r["id"]: r for r in c.read_rows(a.data) if not a.bucket or r["bucket"] == a.bucket}
    out = a.out / "reads.jsonl"
    c.claim(out, form=name, replies=str(a.replies), chains=c.digest(a.replies), questions=c.digest(a.data), made=json.loads(Path(f"{a.replies}.made.json").read_text()), headers=c.HEADER,
            boundaries=[c.PLAN["boundaries"], c.PLAN["code_boundaries"]], tokens=[c.PLAN["read_tokens"], c.PLAN["program_tokens"]])
    have = c.keyed(c.read_rows(out), out)
    chains = [r for key, r in c.keyed(c.read_rows(a.replies), a.replies).items()
              if key not in have and r["id"] in questions and r["sample"] < a.samples]
    # within a chain the prefixes grow and are asked for in this order; the log shows how much of them came from the cache
    print(f"{out}: {len(have)} chains there, {len(chains)} to go", flush=True)
    if not chains:
        c.appender(out).close()
        return False
    prompts = {q: chat.prompt_ids(tokenizer, r["prompt"]) for q, r in questions.items()}
    pending = {}

    def jobs():
        for k, r in enumerate(chains):
            task = questions[r["id"]]["task"]
            most = c.PLAN["code_boundaries"] if task == "code_io" else c.PLAN["boundaries"]
            cuts = c.boundaries(tokenizer, r, most) + [c.thinking_end(r)]
            pending[k] = [cuts, {}]
            for n, cut in enumerate(cuts):
                yield (k, n), prompts[r["id"]] + c.closing(tokenizer, r["token_ids"][:cut], name, c.HEADER[task]), c.read_settings(task)

    longest = max(len(prompts[r["id"]]) + len(r["token_ids"]) for r in chains)
    with c.appender(out) as stream:
        def done(key, output):
            r, (cuts, answers) = chains[key[0]], pending[key[0]]
            task = questions[r["id"]]["task"]
            answers[key[1]] = (c.answer_of(task, output.text), int(c.cut_off(task, output)))
            if len(answers) == len(cuts):
                del pending[key[0]]
                listed, open_ = zip(*(answers[n] for n in range(len(cuts))))
                stream.write(json.dumps({"id": r["id"], "sample": r["sample"], "end": cuts[-1], "cuts": cuts[:-1],
                                         "answers": listed[:-1], "terminal": listed[-1], "open": open_[:-1], "open_end": open_[-1]}) + "\n")
                stream.flush()
        c.Stream(longest + c.PLAN["program_tokens"] + 64, 256).run(jobs(), done, "forced answers")
    return True


def program_key(question, program):
    return f"{question}:{hashlib.sha256(program.encode('utf-8', 'replace')).hexdigest()[:16]}"


def judge(questions, reads, out):
    """Which tests every distinct program passes (stored as they come)."""
    from stopping.long_tasks import judge_workers
    from stopping.settle_judge import judge as run_programs, require
    path = out / "verdicts.jsonl"
    c.claim(path, tests=c.fingerprint({r["id"]: questions[r["id"]]["tests"] for r in reads}))
    seen = {r["key"]: r for r in c.read_rows(path)}
    items = {}
    for r in reads:
        for program in r["answers"] + [r["terminal"]]:
            key = program_key(r["id"], program)
            if key not in seen:
                items[key] = (key, program, questions[r["id"]]["tests"])
    items = list(items.values())
    print(f"{len(seen)} programs judged, {len(items)} to go", flush=True)
    if items:
        require(judge_workers())
    with c.appender(path) as stream:
        for start in range(0, len(items), JUDGE_BATCH):
            batch = items[start:start + JUDGE_BATCH]
            for key, verdict in run_programs(batch, first_failure=False).items():
                seen[key] = {"key": key, **verdict}
                stream.write(json.dumps(seen[key]) + "\n")
            stream.flush()
            print(f"{start + len(batch)}/{len(items)} programs", flush=True)
    print("programs:", dict(collections.Counter(v["status"] for v in seen.values())))
    return {key: v["passes"].replace("T", "0") for key, v in seen.items()}


def label(a):
    questions = {r["id"]: r for r in c.read_rows(a.data)}
    reads = [r for _, r in sorted(c.keyed(c.read_rows(a.out / "reads.jsonl"), "reads").items())]
    code = [r for r in reads if questions[r["id"]]["task"] == "code_io"]
    marks = judge(questions, code, a.out) if code else {}
    rows, count, tokenizer = [], collections.defaultdict(collections.Counter), c.tokenizer_of()
    room = {q: c.PLAN["cap_train"] - len(chat.prompt_ids(tokenizer, r["prompt"])) for q, r in questions.items()}
    for r in reads:
        q = questions[r["id"]]
        answers, terminal = r["answers"], r["terminal"]
        right = lambda answer: c.same_answer(q["task"], answer, str(q["answer"]))  # noqa: E731, B023
        if q["task"] == "code_io":
            right = lambda answer: set(answer) == {"1"}  # noqa: E731
            answers, terminal = [marks[program_key(r["id"], p)] for p in answers], marks[program_key(r["id"], terminal)]
        y = c.agreement(q["task"], answers, terminal)
        zero = int(q["task"] == "code_io" and "1" not in terminal)
        rows.append({"id": r["id"], "sample": r["sample"], "domain": q["domain"], "end": r["end"], "cuts": r["cuts"], "y": y, "room": room[r["id"]],
                     "right": [int(right(answer)) for answer in answers], "right_end": int(right(terminal)),
                     "open": r["open"], "open_end": r["open_end"], "zero_end": zero})
        count[q["domain"]].update(chains=1, places=len(y), stops=sum(y), empty=not terminal, zero=zero, open=r["open_end"], none=not any(y),
                                  wrong=0 if rows[-1]["right_end"] else sum(y))
    c.write_rows(a.out / "labels.jsonl", rows)
    for domain, n in sorted(count.items()):
        print(f"{domain:7} {n['chains']:5} chains, {n['places']:6} boundaries, stop at {100 * n['stops'] / max(1, n['places']):.1f}%, "
              f"{100 * n['wrong'] / max(1, n['stops']):.1f}% of these stops at a wrong last answer; chains without any stop {n['none']}; last answer "
              f"empty {n['empty']}, cut off {n['open']}, program passing no test {n['zero']}")


def fresh(a):
    """Whole answers from two places of every chain with an early stop: from the first stop, and from the chain's own end,
    with the same sampling and the same room. Only the difference of these two is what stopping costs: the chain's own
    answer was sampled otherwise, had more room, and training chains were chosen for being finished."""
    tokenizer, name = c.tokenizer_of(), form()
    questions = {r["id"]: r for r in c.read_rows(a.data)}
    replies = c.keyed(c.read_rows(a.replies))
    out = a.out / "fresh.jsonl"
    c.claim(out, form=name, labels=c.digest(a.out / "labels.jsonl"), sampling=c.SAMPLING["test"], tokens=c.PLAN["answer_tokens"], trained=a.trained)
    have = c.keyed(c.read_rows(out), out)
    close_id = chat.think_ids(tokenizer)[1]
    jobs, starts = [], {}
    for r in c.read_rows(a.out / "labels.jsonl"):
        first = next((cut for cut, y in zip(r["cuts"], r["y"]) if y), None)
        if first is None or (a.trained and first >= r["room"]):
            continue
        for key, cut in (((r["id"], r["sample"]), first), ((r["id"], r["sample"] + c.CONTROL), r["end"])):
            if key not in have:
                starts[key] = c.closing(tokenizer, replies[r["id"], r["sample"]]["token_ids"][:cut], name, c.FULL)
                jobs.append((key, chat.prompt_ids(tokenizer, questions[r["id"]]["prompt"]) + starts[key],
                             dict(c.SAMPLING["test"], max_tokens=c.PLAN["answer_tokens"], seed=c.seed_of("fresh", *key))))
    if not jobs:
        c.appender(out).close()
        return False
    with c.appender(out) as stream:
        def done(key, output):
            ids = starts[key] + list(output.token_ids)
            stream.write(json.dumps({"id": key[0], "sample": key[1], "tokens": len(ids), "closed": True,
                                     "thinking_tokens": ids.index(close_id) + 1, "finished": output.finish_reason == "stop",
                                     "token_ids": ids}) + "\n")
            stream.flush()
        c.Stream(max(len(j[1]) for j in jobs) + c.PLAN["answer_tokens"] + 64, 256).run(jobs, done, "fresh answers", len(jobs))
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("where", "form", "read", "label", "fresh"))
    parser.add_argument("--data", type=Path)
    parser.add_argument("--replies", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--samples", type=int, default=10 ** 6, help="read: only samples below this number")
    parser.add_argument("--bucket", help="read: only the questions of this length bucket")
    parser.add_argument("--trained", action="store_true", help="fresh: only first stops that training keeps, not those behind its length limit")
    a = parser.parse_args()
    if a.what == "where":
        where()
    elif a.what == "form":
        if not FORM.exists():
            run_form()
            return True
    elif a.what == "label":
        label(a)
    else:
        return {"read": read, "fresh": fresh}[a.what](a)


if __name__ == "__main__":
    if main():
        chat.leave()
