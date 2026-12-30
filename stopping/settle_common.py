"""What the scripts of the study "Does Settle hold on long reasoning?" share (PREREGISTRATION.md).

All registered numbers are in PLAN, once. SMOKE=1 in the environment replaces them with tiny ones and moves every
file to runs/settle_smoke: the whole chain then runs through on one card in well under an hour, to find faults
before the real run. Nothing a smoke run writes is a result.

Also here: files that survive a kill in the middle of a line, a vLLM loop that hands over every reply the moment
it is finished, the boundaries of Settle (arXiv 2609.38997, appendix A), and the forced short answers.
"""

import functools
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")           # vLLM and the Hub client report about the machine otherwise
os.environ.setdefault("DO_NOT_TRACK", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation import chat  # noqa: E402

MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen3-4B")
MODEL_REVISION = "1cfa9a7208912126459214e8b04321603b3df60c" if MODEL == "Qwen/Qwen3-4B" else None
SMOKE = os.environ.get("SMOKE") == "1"
ROOT = Path(os.environ.get("SETTLE_ROOT", "runs/settle_smoke" if SMOKE else "runs/settle"))
CKPT = Path(os.environ.get("SETTLE_CKPT", "checkpoints/settle_smoke" if SMOKE else "checkpoints/settle"))

SAMPLING = {
    "test": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0},      # as in every earlier long run
    "train": {"temperature": 1.0, "top_p": 1.0},                                  # Settle's rollouts
    "math500": {"temperature": 0.6, "top_p": 0.95},                               # Settle's test
    "greedy": {"temperature": 0.0},
}
DEVICE = os.environ.get("SETTLE_DEVICE", "cuda")       # "cpu" only in stopping/settle_test.py
CONFSFT = ("sudoparsa/ConfSFT-Qwen3-4B", "ca7cc3d57dd491e6ab10293b7fd237b60f44354b")

PLAN = {
    "short": 2000, "long": 8192,                    # limits of the length buckets (base thinking tokens); the upper one is the
                                                    # training length, so that no training chain is as long as a "long" question
    "cap_train": 8192, "cap_test": 32768, "cap_math500": 16384,
    "deep": (8192, 32768), "near": (0, 32, 64, 128, 256),       # the same-question signal: depth of both boundaries, distances
    "rep": {"questions": 50, "first": 6, "rollouts": 20, "low": 0.25, "high": 0.75, "round": 100},
    "train": {"math": 250, "code": 125, "choice": 125, "rollouts": 2},
    "test": {"<2k": {"math": 20, "code": 20, "choice": 20}, "2-8k": {"math": 20, "code": 20, "choice": 20},
             "8-32k": {"math": 48, "code": 48, "choice": 24}},
    "test2": {"8-32k": {"math": 48, "code": 48, "choice": 24}},
    "candidates": 500,                              # per domain and look: 3 x 500 = the registered 1,500
    "min_long": 100,
    "form_places": 500, "math500": 500, "math500_samples": 4,
    "probe": {"math": 160, "code": 60, "choice": 160},          # only without the earlier calibration; programs give no place for the form
    "label_questions": 20,                          # a domain's labels count as checked only with this many questions that have an early stop
    "signal_questions": 30, "signal_pairs": 100,    # fewer than this say nothing about the same-question signal
    "unsolved": 8, "unsolved_samples": 4,           # long questions the base missed twice: per domain, replies per arm
    "min_second": 100, "tight": 32,                 # new long questions a second look needs; the signal's main distance
    "side_samples": 4, "weak": 0.025,               # replies of the two side arms (long questions only); the weaker stop weight
    "cap_answer": 4096,                             # the fixed cap's answers may be longer than a label's: in the cap's favour
    "base_samples": 16, "samples": 8, "signal_samples": 8, "seeds": (0, 1, 2),
    "epochs": 3, "read_tokens": 16, "program_tokens": 2048, "answer_tokens": 2048,
    "boundaries": 40, "code_boundaries": 12,
}
if SMOKE:
    PLAN.update({
        "short": 700, "long": 1200, "cap_train": 1500, "cap_test": 3000, "cap_math500": 2500, "deep": (600, 3000),
        "rep": {"questions": 8, "first": 2, "rollouts": 4, "low": 0.0, "high": 1.0, "round": 12},
        "train": {"math": 8, "code": 4, "choice": 4, "rollouts": 2},
        "test": {b: {"math": 2, "code": 2, "choice": 2} for b in ("<2k", "2-8k", "8-32k")},
        "test2": {"8-32k": {"math": 2, "code": 2, "choice": 2}},
        "candidates": 24, "min_long": 0, "form_places": 40, "math500": 16, "math500_samples": 2,
        "probe": {"math": 6, "code": 6, "choice": 6}, "label_questions": 1, "signal_questions": 1, "signal_pairs": 1,
        "unsolved": 1, "unsolved_samples": 2, "min_second": 0, "tight": 128, "side_samples": 2, "cap_answer": 2048, "base_samples": 4, "samples": 2, "signal_samples": 2, "epochs": 1,
    })
BUCKETS = ("<2k", "2-8k", "8-32k")
DOMAINS = ("math", "code", "choice")
ATTEMPT = int(os.environ.get("ATTEMPT") or ((ROOT / "attempt").read_text() if (ROOT / "attempt").exists() else 1))
TRY = "" if ATTEMPT == 1 else str(ATTEMPT)          # the replication's repeats keep their files apart: rep, rep2, rep3


def bucket_of(thinking):
    return "<2k" if thinking < PLAN["short"] else "2-8k" if thinking < PLAN["long"] else "8-32k"


CONTROL = 1000          # a fresh answer written at the chain's own end is stored as sample + CONTROL
ENDS = 10


class Ends(SystemExit):
    """The study ends here, by its own rules: not a fault, so chains/settle.py neither tries again nor calls it one."""

    def __init__(self, why):
        super().__init__(ENDS)
        self.why = why
        print(why, flush=True)

    def __str__(self):
        return self.why


# ---- files ---------------------------------------------------------------------------------------------------

def read_rows(path, whole=False):
    """Rows of a jsonl file; a missing file is empty. A row counts once its line has ended: what a killed job left of its
    last line is no row, even when it happens to be whole - appender() cuts off exactly the same. whole=True is for files
    this study did not write: there the last line counts too, ended or not."""
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8", newline="\n") as stream:
        for k, line in enumerate(stream):
            if not (whole or line.endswith("\n")) or not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                raise ValueError(f"{path}: line {k + 1} is broken") from None
    return rows


def appender(path):
    """The file opened for appending, a half-written last line cut off first."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        data = path.read_bytes()
        if data and not data.endswith(b"\n"):
            with path.open("r+b") as stream:
                stream.truncate(data.rfind(b"\n") + 1)
    return path.open("a", encoding="utf-8", newline="\n")


def write_rows(path, rows):
    """Whole file at once, in place only when complete."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    os.replace(temporary, path)


def keyed(rows, name=""):
    """(id, sample) -> row; the same pair twice is a fault, never silently dropped."""
    table = {(r["id"], r["sample"]): r for r in rows}
    if len(table) != len(rows):
        raise ValueError(f"{name}: {len(rows) - len(table)} replies are in the file twice")
    return table


def remove(path):
    """Deletes a file or folder of this study, and nothing outside its two folders."""
    import shutil
    path = Path(path).resolve()
    if not any(root.resolve() in path.parents for root in (ROOT, CKPT)):
        raise SystemExit(f"{path} is not inside {ROOT} or {CKPT}: not deleted")
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def claim(path, **settings):
    """Remembers next to a file what it is made with, and refuses to go on with a file made otherwise: replies of two
    models or two settings never end up in one file."""
    note = Path(str(path) + ".made.json")
    settings = json.loads(json.dumps(settings, default=str))
    if note.exists():
        before = json.loads(note.read_text(encoding="utf-8"))
        if before != settings:
            changed = [k for k in sorted(before.keys() | settings.keys()) if before.get(k) != settings.get(k)]
            raise SystemExit(f"{path} was made with other settings ({', '.join(changed)}). Move it away or use another SETTLE_ROOT")
        return
    if Path(path).exists() and Path(path).stat().st_size:
        raise SystemExit(f"{path} is there, but not what it was made with ({note.name} is missing)")
    note.parent.mkdir(parents=True, exist_ok=True)
    note.write_text(json.dumps(settings, indent=1), encoding="utf-8")


def model_identity(model=None, revision=None):
    """What a model is, not where it lies: name and commit, or the fingerprint of the training that made it."""
    if not model:
        return [MODEL, MODEL_REVISION]
    made = Path(model).parent / "done.json"
    return ["trained", json.loads(made.read_text())["fingerprint"]] if made.exists() else [str(model), revision]


def program(path):
    """A Python file as what it does: comments, docstrings and layout do not count."""
    import ast
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)) and node.body and ast.get_docstring(node, clean=False) is not None:
            node.body = node.body[1:] or [ast.Pass()]
    return ast.dump(tree)


def fingerprint(*parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


def seed_of(*parts):
    """A seed fixed by what it is for, so that shards, restarts and the order of the work do not change a reply."""
    return int.from_bytes(hashlib.sha256(":".join(map(str, parts)).encode()).digest()[:4], "big") % (2 ** 31)


def question_id(domain, prompt):
    return f"{domain}-{hashlib.sha256(json.dumps(prompt).encode()).hexdigest()[:12]}"


# ---- tokenizer and engine ------------------------------------------------------------------------------------

@functools.lru_cache(maxsize=2)
def tokenizer_of(name=MODEL):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(name, revision=MODEL_REVISION if name == MODEL else None)


class Stream:
    """vLLM, one reply at a time: run() calls done(key, output) as soon as a reply is finished, so a kill loses
    only what was still being written, and the caller stores it at once. Requests are handed over a few hundred at
    a time. (LLM.generate returns nothing before its last reply is complete.)"""

    def __init__(self, longest, max_seqs, model=None, revision=None, memory=0.90):
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        from vllm import LLM
        model, revision = (str(model), revision) if model else (MODEL, MODEL_REVISION)
        self.max_seqs = max_seqs
        # without its own revision vLLM looks for the tokenizer at the model's: a commit the tokenizer's repository does not have
        self.llm = LLM(model=model, revision=revision, tokenizer=MODEL,
                       tokenizer_revision=MODEL_REVISION or (None if Path(MODEL).exists() else "main"), enable_prefix_caching=True,
                       gpu_memory_utilization=memory, seed=0, max_model_len=min(40960, longest + 64),
                       max_num_seqs=max_seqs, **chat.engine_options(model, revision))

    def run(self, jobs, done, label="", total=None):
        """jobs: iterable of (key, prompt token ids, sampling settings)."""
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind
        engine, waiting, jobs = self.llm.llm_engine, {}, iter(jobs)
        started, spoke, tokens, finished, number, more = time.monotonic(), time.monotonic(), 0, 0, 0, True
        asked, cached, said = 0, 0, 0
        while more or waiting:
            while more and len(waiting) < 2 * self.max_seqs:
                job = next(jobs, None)
                if job is None:
                    more = False
                    break
                key, ids, settings = job
                params = SamplingParams(**settings)
                params.output_kind = RequestOutputKind.FINAL_ONLY
                engine.add_request(str(number), {"prompt_token_ids": list(ids)}, params)
                waiting[str(number)] = key
                number += 1
            for output in engine.step() if waiting else []:
                if output.finished:
                    done(waiting.pop(output.request_id), output.outputs[0])
                    finished += 1
                    tokens += len(output.outputs[0].token_ids)
                    asked += len(output.prompt_token_ids or ())
                    cached += getattr(output, "num_cached_tokens", None) or 0
            # the chain takes silence for a hang, so this speaks only when a reply was finished since it last did
            if (time.monotonic() - spoke > 60 and finished > said) or not (more or waiting):
                spoke, seconds, said = time.monotonic(), time.monotonic() - started, finished
                print(f"{label}: {finished}{f'/{total}' if total else ''} replies, {tokens / 1e6:.2f} M tokens, "
                      f"{seconds / 60:.0f} min, {tokens / max(1, seconds):.0f} tokens/s, {100 * cached / max(1, asked):.0f}% of the prompts from the cache", flush=True)
        return tokens, time.monotonic() - started


def seqs_for(cap):
    """Replies at once. Qwen3-4B keeps 147 kB per token (36 layers x 8 heads x 128 x 2 x 2 bytes), about 115 GB of an H200
    are left for that: 780,000 tokens. Replies of 17,000 tokens are half written on average, so 80 of them fill 680,000."""
    return 256 if cap <= 8192 else 192 if cap <= 16384 else 80


# ---- boundaries ----------------------------------------------------------------------------------------------
# On the tokenizer's own pieces, where a space is "Ġ" and a newline "Ċ": every piece is then a plain string and
# the lengths add up, whatever bytes it stands for.

_CUE = r"(?=[Ġ]*(?:Wait|But|Alternatively|LetĠme|Hmm)(?![a-z]))"
_PLACE = re.compile(r"Ċ[Ġ]*Ċ+|[.!?][\"')\]*]*Ċ*" + _CUE)


def thinking_end(row):
    """Index of the first </think>, or the length of a reply that never closed."""
    return row["thinking_tokens"] - 1 if row["closed"] else len(row["token_ids"])


def places(tokenizer, ids, end):
    """Every position (number of generated tokens before it) after a paragraph break, or after a sentence that is
    followed by Wait, But, Alternatively, Let me or Hmm; in order, before `end`."""
    pieces = tokenizer.convert_ids_to_tokens(ids[:end])
    at, position = {}, 0
    for k, piece in enumerate(pieces):
        position += len(piece)
        at[position] = k + 1
    text = "".join(pieces)
    return [at[m.end()] for m in _PLACE.finditer(text) if at.get(m.end(), end) < end]


def boundaries(tokenizer, row, most):
    """Settle's boundaries: the first after 32 tokens, at least 16 apart, at most `most`, spread evenly."""
    kept = []
    for cut in places(tokenizer, row["token_ids"], thinking_end(row)):
        if cut >= 32 and (not kept or cut - kept[-1] >= 16):
            kept.append(cut)
    if len(kept) > most:
        kept = [kept[round(i * (len(kept) - 1) / (most - 1))] for i in range(most)]
    return kept


# ---- forced answers ------------------------------------------------------------------------------------------

HEADER = {"math_boxed": "\n\n**Final Answer**\n\\boxed{", "multiple_choice": "\n\nFinal answer:", "code_io": "\n\n```python\n"}
FULL = "\n\n"           # an answer in the model's own words


def before_close(tokenizer, ids, form):
    """The thinking as it stands ("as_is"), or ending in the single newline the model itself writes before
    </think> ("newline"). The last two tokens are written anew, because ".\\n\\n" is one token."""
    ids = list(ids)
    if form == "as_is":
        return ids
    tail = tokenizer.decode(ids[-2:])
    if "\ufffd" in tail:            # half a character: leave it, add the newline
        return ids + tokenizer.encode("\n", add_special_tokens=False)
    return ids[:-2] + tokenizer.encode(tail.rstrip("\n") + "\n", add_special_tokens=False)


def closing(tokenizer, ids, form, header):
    """Thinking so far -> the same, closed, with the start of the answer."""
    return (before_close(tokenizer, ids, form) + [chat.think_ids(tokenizer)[1]]
            + tokenizer.encode(header, add_special_tokens=False))


def read_settings(task):
    if task == "code_io":
        return dict(SAMPLING["greedy"], max_tokens=PLAN["program_tokens"], stop=["```"])
    return dict(SAMPLING["greedy"], max_tokens=PLAN["read_tokens"])


def answer_of(task, text):
    """What a forced short read-out says: the content of the box, the letter, or the program."""
    if task == "code_io":
        return text
    if task == "multiple_choice":
        from stopping.answers import _LABEL, clean_answer
        first = text.strip().split("\n")[0]
        label = _LABEL.match(clean_answer(first)) if first else None
        return label.group(1).upper() if label else ""
    depth = 1
    for k, letter in enumerate(text):
        depth += (letter == "{") - (letter == "}")
        if depth == 0:
            return text[:k].strip()
    return text.split("\n")[0].strip()          # 16 tokens were not enough to close the box


def cut_off(task, output):
    """Did the short read-out end before its answer did? Two such answers can look alike by accident; they are counted."""
    if task == "multiple_choice":
        return False
    if task == "code_io":
        return output.finish_reason == "length"
    depth = 1
    for letter in output.text:
        depth += (letter == "{") - (letter == "}")
        if depth == 0:
            return False
    return True


@functools.lru_cache(maxsize=200_000)
def same_answer(task, a, b):
    """Same answer whatever its form; an empty one equals nothing. Programs are compared by the tests they pass
    (stopping/settle_labels.py puts those marks in place of the program). One that passes no test says nothing about what the
    model has settled on - two broken programs are not the same answer - so it counts like an empty one."""
    if not a or not b or (task == "code_io" and "1" not in a):
        return False
    if a == b:
        return True
    if task != "math_boxed":
        return False
    from evaluation.reference import grade_math
    return bool(grade_math(b, "\\boxed{" + a + "}")[0])


def agreement(task, answers, terminal):
    """Settle's labels: 1 where this and every later answer equals the terminal one."""
    labels, still = [], True
    for answer in reversed(answers):
        still = still and same_answer(task, answer, terminal)
        labels.append(int(still))
    return labels[::-1]
