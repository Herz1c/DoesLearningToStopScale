"""Forced answers along a chain, and Settle's labels from them.

    python stopping/settle_labels.py where                                   # token before </think> (processor)
    python stopping/settle_labels.py form                                    # which forced form (card, minutes)
    python stopping/settle_labels.py read  --data L --replies R --out X      # answers at up to 40 boundaries (card)
    python stopping/settle_labels.py label --data L --out X                  # programs judged, labels (processor)
    python stopping/settle_labels.py fresh --data L --replies R --out X      # a full answer at the first "stop" (card)

read    X/reads.jsonl: per chain the boundaries, the forced answer at each, and the one at the chain's own end. The
        prefixes of one chain are asked for one after the other, so the engine's cache computes each token once.
label   X/labels.jsonl: per chain "cuts" and "y" (1 = stop: this and every later answer equals the last one).
        Programs count as equal when they pass exactly the same tests; right or wrong plays no part.
fresh   X/fresh.jsonl: replies in the usual form (thinking up to the first "stop" boundary, </think>, an answer in
        the model's own words), graded like any other by stopping/settle_grade.py. Describes the labels; trains nothing.
"""

import argparse
import collections
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation import chat  # noqa: E402
from stopping import settle_common as c  # noqa: E402

FORM = c.ROOT / "form.json"
WORKER = str(Path(__file__).resolve().parents[1] / "evaluation" / "lcb_all_worker.py")
JUDGE_BATCH = 600


def form():
    return json.loads(FORM.read_text())["form"]


# ---- before training -----------------------------------------------------------------------------------------

def where():
    tokenizer, table, kinds = c.tokenizer_of(), collections.Counter(), collections.Counter()
    for r in c.read_rows(c.ROOT / "probe" / "replies.jsonl"):
        if r["closed"]:
            before = tokenizer.convert_ids_to_tokens(r["token_ids"][max(0, r["thinking_tokens"] - 4):r["thinking_tokens"] - 1])
            text = "".join(before)
            newlines = len(text) - len(text.rstrip("Ċ"))
            kinds["one newline" if newlines == 1 else "two or more" if newlines else "no newline"] += 1
            table[before[-1] if before else "(nothing)"] += 1
    total = sum(kinds.values()) or 1
    lines = [f"natural </think> in {total} base chains follows:"]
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
    """Registered: the form that agrees more often with the chain's own answer; the single newline below 2 points."""
    share = {name: 100 * sum(values) / max(1, len(values)) for name, values in agree.items()}
    return ("newline" if abs(share["as_is"] - share["newline"]) < 2 else max(share, key=share.get)), share


def run_form():
    tokenizer = c.tokenizer_of()
    questions = {r["id"]: r for r in c.read_rows(c.ROOT / "probe" / "questions.jsonl")}
    chosen, own = [], {}
    for k, r in enumerate(c.read_rows(c.ROOT / "probe" / "replies.jsonl")):
        q = questions[r["id"]]
        if not (r["closed"] and r["finished"]) or q["task"] == "code_io":
            continue
        own[k] = own_answer(q["task"], tokenizer.decode(r["token_ids"], skip_special_tokens=True))
        pieces = tokenizer.convert_ids_to_tokens(r["token_ids"])
        ends = [cut for cut in c.places(tokenizer, r["token_ids"], c.thinking_end(r)) if cut >= 32 and pieces[cut - 1].endswith("ĊĊ")]
        rng = random.Random(f"form:{r['id']}:{r['sample']}")
        if own[k]:
            chosen += [(k, q, r["token_ids"][:cut]) for cut in rng.sample(ends, min(3, len(ends)))]
    chosen = random.Random("form").sample(chosen, min(c.PLAN["form_places"], len(chosen)))
    prompts = {q["id"]: chat.prompt_ids(tokenizer, q["prompt"]) for _, q, _ in chosen}
    jobs = [((n, name), prompts[q["id"]] + c.closing(tokenizer, ids, name, c.HEADER[q["task"]]), c.read_settings(q["task"]))
            for n, (_, q, ids) in enumerate(chosen) for name in ("as_is", "newline")]
    agree = {"as_is": [], "newline": []}

    def done(key, output):
        k, q, _ = chosen[key[0]]
        agree[key[1]].append(c.same_answer(q["task"], c.answer_of(q["task"], output.text), own[k]))
    c.Stream(max(len(j[1]) for j in jobs) + 32, 256).run(jobs, done, "forced forms", len(jobs))
    name, share = choose_form(agree)
    FORM.write_text(json.dumps({"form": name, "agreement": share, "places": len(chosen)}, indent=1))
    print(f"{len(chosen)} paragraph ends; agreement with the chain's own answer: as it stands {share['as_is']:.1f}%, "
          f"single newline {share['newline']:.1f}% -> {name}")


# ---- along the chains ----------------------------------------------------------------------------------------

def read(a):
    tokenizer, name = c.tokenizer_of(), form()
    questions = {r["id"]: r for r in c.read_rows(a.data) if not a.bucket or r["bucket"] == a.bucket}
    out = a.out / "reads.jsonl"
    have = c.keyed(c.read_rows(out), out)
    chains = [r for key, r in c.keyed(c.read_rows(a.replies), a.replies).items()
              if key not in have and r["id"] in questions and r["sample"] < a.samples]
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
            answers[key[1]] = c.answer_of(questions[r["id"]]["task"], output.text)
            if len(answers) == len(cuts):
                del pending[key[0]]
                listed = [answers[n] for n in range(len(cuts))]
                stream.write(json.dumps({"id": r["id"], "sample": r["sample"], "end": cuts[-1], "cuts": cuts[:-1],
                                         "answers": listed[:-1], "terminal": listed[-1]}) + "\n")
                stream.flush()
        c.Stream(longest + c.PLAN["program_tokens"] + 64, 256).run(jobs(), done, "forced answers")
    return True


def run_all(items, workers):
    """[(key, program, tests)] -> {key: marks}, in the sandbox, `workers` side by side."""
    from concurrent.futures import ThreadPoolExecutor
    from stopping.code_tasks import sandbox_command

    def run(share):
        payload = "".join(json.dumps({"key": k, "code": p, "tests": t}) + "\n" for k, p, t in share)
        finished = subprocess.run(sandbox_command(WORKER), input=payload, text=True, capture_output=True)
        found = {v["key"]: v["passes"] for v in map(json.loads, filter(str.strip, finished.stdout.splitlines()))}
        if len(found) < len(share):         # a judge that died is no verdict on a program
            raise RuntimeError(f"the judge returned {len(found)} of {len(share)} verdicts: {finished.stderr.strip()[-300:]}")
        return found
    merged = {}
    with ThreadPoolExecutor(workers) as pool:
        for part in pool.map(run, [s for s in (items[i::workers] for i in range(workers)) if s]):
            merged.update(part)
    return merged


def program_key(question, program):
    return f"{question}:{hashlib.sha256(program.encode('utf-8', 'replace')).hexdigest()[:16]}"


def judge(questions, reads, out):
    """Marks of every distinct program (stored as they come). Programs out of time run once more on a third of the
    workers: time limits on a busy machine are not believed."""
    from stopping.long_tasks import judge_workers
    path = out / "verdicts.jsonl"
    marks = {r["key"]: r["passes"] for r in c.read_rows(path)}
    items = {}
    for r in reads:
        for program in r["answers"] + [r["terminal"]]:
            key = program_key(r["id"], program)
            if key not in marks:
                items[key] = (key, program, questions[r["id"]]["tests"])
    items = list(items.values())
    print(f"{len(marks)} programs judged, {len(items)} to go", flush=True)
    if items:
        from stopping.settle_grade import judge_works
        judge_works()
    workers = judge_workers()
    with c.appender(path) as stream:
        for start in range(0, len(items), JUDGE_BATCH):
            batch = items[start:start + JUDGE_BATCH]
            found = run_all(batch, workers)
            slow = [i for i in batch if "T" in found[i[0]]]
            if slow and workers > 1:
                found.update(run_all(slow, max(1, workers // 3)))
            for key, passes in found.items():
                stream.write(json.dumps({"key": key, "passes": passes}) + "\n")
            stream.flush()
            marks.update(found)
            print(f"{start + len(batch)}/{len(items)} programs, {len(slow)} of this batch out of time at first", flush=True)
    return {key: passes.replace("T", "0") for key, passes in marks.items()}


def label(a):
    questions = {r["id"]: r for r in c.read_rows(a.data)}
    reads = c.read_rows(a.out / "reads.jsonl")
    code = [r for r in reads if questions[r["id"]]["task"] == "code_io"]
    marks = judge(questions, code, a.out) if code else {}
    rows, count = [], collections.defaultdict(lambda: [0, 0, 0, 0])
    for r in reads:
        q = questions[r["id"]]
        answers, terminal = r["answers"], r["terminal"]
        if q["task"] == "code_io":
            answers, terminal = [marks[program_key(r["id"], p)] for p in answers], marks[program_key(r["id"], terminal)]
        y = c.agreement(q["task"], answers, terminal)
        rows.append({"id": r["id"], "sample": r["sample"], "domain": q["domain"], "end": r["end"], "cuts": r["cuts"], "y": y})
        for k, value in enumerate((1, len(y), sum(y), not terminal)):
            count[q["domain"]][k] += value
    c.write_rows(a.out / "labels.jsonl", rows)
    for domain, (chains, places, stops, empty) in sorted(count.items()):
        print(f"{domain:7} {chains:5} chains, {places:6} boundaries, stop at {100 * stops / max(1, places):.1f}%; "
              f"no answer at the chain's end: {empty}")


def fresh(a):
    tokenizer, name = c.tokenizer_of(), form()
    questions = {r["id"]: r for r in c.read_rows(a.data)}
    replies = c.keyed(c.read_rows(a.replies))
    out = a.out / "fresh.jsonl"
    have = c.keyed(c.read_rows(out), out)
    close_id = chat.think_ids(tokenizer)[1]
    jobs, starts = [], {}
    for r in c.read_rows(a.out / "labels.jsonl"):
        key = (r["id"], r["sample"])
        cut = next((cut for cut, y in zip(r["cuts"], r["y"]) if y), r["end"])
        if key in have:
            continue
        starts[key] = c.closing(tokenizer, replies[key]["token_ids"][:cut], name, c.FULL)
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
