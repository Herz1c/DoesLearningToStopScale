"""Grades stored responses with each benchmark's own scorer and counts tokens.

    python tc_bench/grade.py --model base [--benches aime26,...]      # all benchmarks with records by default

Writes runs/<model>/<bench>/graded.jsonl: id, seed, correct (0/1), extracted answer, truncated, looping,
thinking / answer / total tokens. Only the answer after </think> is graded; a response whose thinking never
closed (cut at the cap) is truncated and scores 0, as in the ThinkingCap tables.

Scorers: MathArena's parser and grader (AIME, HMMT), LiveCodeBench's testing_util in a bubblewrap sandbox,
IFBench's own checkers (prompt-level loose is the headline, strict is stored too), a final-answer
multiple-choice extractor (GPQA, MMLU-Pro, MMMLU, RealWorldQA letter questions), exact match after normalising
(RealWorldQA free-form), and the AA-LCR v1.1 equality checker prompts with the judge given by JUDGE_URL /
JUDGE_MODEL (see README).
"""

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "vendored"))
from common import BENCHES, DATA, MODELS, RUNS  # noqa: E402

LOOP_TAIL, LOOP_RATIO = 20000, 0.10


# ---------------------------------------------------------------- tokens, truncation, loops

_tokenizer = None


def tokens(text):
    global _tokenizer
    if _tokenizer is None:
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer
        from common import BASE_REVISION
        _tokenizer = Tokenizer.from_file(hf_hub_download(MODELS["base"], "tokenizer.json", revision=BASE_REVISION))
    return len(_tokenizer.encode(text, add_special_tokens=False).ids) if text else 0


def looping(record):
    """Compression-based loop detector: the last 20,000 characters of the response compress below 10%.
    Ordinary reasoning compresses to about 30-40% with zlib; a chain that repeats itself to well under 10%."""
    tail = ((record.get("reasoning") or "") + (record.get("content") or ""))[-LOOP_TAIL:].encode()
    return len(tail) >= LOOP_TAIL and len(zlib.compress(tail, 9)) / len(tail) < LOOP_RATIO


def split_thinking(record):
    """Make the split independent of the server's reasoning parser: some versions return a think block that never
    closed as content instead of reasoning. Then a response cut at the cap would be graded on its thinking and
    count 0 thinking tokens. The prompt already opens <think>, so everything before </think> is thinking."""
    if not record.get("reasoning"):
        content = record.get("content") or ""
        if "</think>" in content:
            record["reasoning"], record["content"] = content.split("</think>", 1)
        elif record.get("finish_reason") == "length":
            record["reasoning"], record["content"] = content, ""
    return record


def truncated(record):
    return record.get("finish_reason") == "length" and not (record.get("content") or "").strip()


class Timeout(Exception):
    pass


def with_alarm(seconds, function, *args):
    """sympy can hang on a pathological answer; MathArena then counts it wrong."""
    def handler(signum, frame):
        raise Timeout()
    old = signal.signal(signal.SIGALRM, handler)
    signal.alarm(seconds)
    try:
        return function(*args)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


# ---------------------------------------------------------------- scorers

def grade_math(question, record):
    from matharena_grader import extract_and_grade
    try:
        answer, correct, _ = with_alarm(60, extract_and_grade, [{"role": "assistant", "content": record["content"]}],
                                        record["completion_tokens"], question["answer"], {"strict_parsing": False})
    except (Timeout, Exception) as error:      # noqa: BLE001 - a parse failure is a wrong answer
        return False, f"error: {type(error).__name__}"
    return bool(correct), None if answer is None else str(answer)[:200]


# simple-evals (openai/simple-evals, common.py): the MMMLU answer patterns and the letter forms they normalise.
MULTILINGUAL_ANSWER_REGEXES = [
    r"Answer\s*:", r"Answer\s*:​​​​​​", r"উত্তর\s*:", r"उत्तर\s*:", r"উত্তরঃ", r"উত্তর\s*:", r"Antwort\s*:",
    r"답변\s*:", r"정답\s*:", r"답\s*:", r"答案\s*：", r"答案\s*:", r"答\s*：", r"答\s*:", r"答复\s*：", r"答曰\s*：",
    r"الإجابة:", r"الجواب:", r"إجابة:", r"الإجابة النهائية:", r"الإجابة الصحيحة:", r"الإجابة الصحيحة هي:",
    r"الإجابة هي:", r"الجواب النهائي:", r"Respuesta\s*:", r"Risposta\s*:", r"答え\s*:", r"答え\s*：", r"回答\s*:",
    r"回答\s*：", r"解答\s*:", r"Jawaban\s*:", r"Réponse\s*:", r"Resposta\s*:", r"Jibu\s*:", r"Idahun\s*:",
    r"Ìdáhùn\s*:", r"Idáhùn\s*:", r"Àmọ̀nà\s*:", r"Àdáhùn\s*:", r"Ànúgọ\s*:", r"Àṣàyàn\s*:",
]
MULTILINGUAL_ANSWER_PATTERN = r"(?i){}[ \t]*([A-D]|[أ-د]|[অ]|[ব]|[ড]|[ঢ]|[Ａ]|[Ｂ]|[Ｃ]|[Ｄ])"
LETTER_FORMS = {"أ": "A", "ب": "B", "ج": "C", "د": "D", "অ": "A", "ব": "B", "ড": "C", "ঢ": "D",
                "Ａ": "A", "Ｂ": "B", "Ｃ": "C", "Ｄ": "D"}


def multilingual_answer(text):
    found = None
    for answer_regex in MULTILINGUAL_ANSWER_REGEXES:
        match = re.search(MULTILINGUAL_ANSWER_PATTERN.format(answer_regex), text)
        if match:
            found = LETTER_FORMS.get(match.group(1), match.group(1)).strip().upper()
            break
    return found or ""


def grade_mcq(question, record):
    from mcq_extract import extract_final_mcq_answer, extract_mcq_answer
    letters = list(question["meta"]["letters"])
    choice = extract_final_mcq_answer(record["content"], letters) or extract_mcq_answer(record["content"], letters)
    if not choice and len(letters) == 4:       # MMMLU (and GPQA): simple-evals' multilingual "Answer:" forms
        choice = multilingual_answer(record["content"])
    return choice == question["answer"], choice


def normalise(text):
    text = re.sub(r"\\boxed\{(.*)\}", r"\1", text.strip())
    text = text.strip().strip("*").strip().rstrip(".").strip().lower()
    return re.sub(r"\s+", " ", text)


def grade_realworldqa(question, record):
    gold = question["answer"]
    if re.fullmatch(r"[A-Fa-f]", gold):
        from mcq_extract import extract_final_mcq_answer
        choice = extract_final_mcq_answer(record["content"], list("ABCDEF"))
        return choice == gold.upper(), choice
    content = record["content"].strip()
    lines = [l for l in content.splitlines() if l.strip()]
    candidates = {normalise(content)} | ({normalise(lines[-1])} if lines else set())
    candidates |= {normalise(m) for m in re.findall(r"(?i)answer\s*[:：]\s*(.+)", content)}
    return normalise(gold) in candidates, (lines[-1][:100] if lines else "")


def grade_ifbench(question, record):
    import ifbench_evaluation_lib as lib
    meta = question["meta"]
    out = {}
    for mode, test in (("strict", lib.test_instruction_following_strict), ("loose", lib.test_instruction_following_loose)):
        example = lib.InputExample(key=question["id"], instruction_id_list=list(meta["instruction_id_list"]),
                                   prompt=meta["prompt"], kwargs=[dict(k) for k in meta["kwargs"]])
        try:
            out[mode] = test(example, {meta["prompt"]: record["content"]}).follow_all_instructions
        except Exception:      # noqa: BLE001 - a checker crash on odd output counts as not followed
            out[mode] = False
    return out["loose"], {"strict": out["strict"]}


def extract_code(text):
    """lcb_runner extract_code: the last ``` ... ``` block."""
    lines = text.split("\n")
    fences = [i for i, line in enumerate(lines) if "```" in line]
    if len(fences) < 2:
        return ""
    return "\n".join(lines[fences[-2] + 1:fences[-1]])


def sandbox_command():
    """Same layout as stopping/code_tasks.py: the system read-only, home/project/tmp hidden, only the environment
    and the worker mounted back, no network, memory and CPU limits."""
    environment = Path(sys.prefix).resolve()
    python = Path(sys.prefix) / "bin" / "python"
    worker = HERE / "lcb_worker.py"
    paths = [environment, Path(sys.base_prefix).resolve(), HERE]
    link = python
    while link.is_symlink():
        link = Path(os.path.normpath(link.parent / os.readlink(link)))
        paths += [link.parent.parent, link.parent.parent.resolve()]
    hidden = (Path("/home"), Path("/mnt"), Path("/root"), Path("/tmp"))
    command = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
               "--ro-bind", "/", "/", "--tmpfs", "/home", "--tmpfs", "/mnt", "--tmpfs", "/root",
               "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]
    for path in dict.fromkeys(paths):
        if path.exists() and any(h == path or h in path.parents for h in hidden):
            command += ["--ro-bind", str(path), str(path)]
    command += ["--chdir", "/tmp", "--setenv", "HOME", "/tmp", "--setenv", "PATH", "/usr/bin:/bin",
                "--setenv", "OMP_NUM_THREADS", "1", "--setenv", "OPENBLAS_NUM_THREADS", "1",
                shutil.which("prlimit") or "/usr/bin/prlimit", f"--as={4 << 30}", "--",
                str(environment / "bin/python"), str(worker)]
    return command


def run_lcb(code, input_output, n_tests):
    if not code.strip():
        return False, {"error": "no code block"}
    try:
        finished = subprocess.run(sandbox_command(), input=json.dumps({"code": code, "input_output": input_output}),
                                  text=True, capture_output=True, timeout=(6 + 1) * n_tests + 30)
        verdict = json.loads(finished.stdout.strip().splitlines()[-1])
    except subprocess.TimeoutExpired:
        return False, {"error": "global timeout"}
    except (json.JSONDecodeError, IndexError):
        return False, {"error": f"worker: {finished.stderr.strip()[-300:]}"}
    results = verdict["results"]
    passed = len(results) == n_tests and all(r is True for r in results)
    return passed, {"passed_tests": sum(r is True for r in results), "tests": n_tests, **verdict["metadata"]}


def grade_livecodebench(records, questions, workers):
    tests = {}

    def one(record):
        qid = record["id"]
        if qid not in tests:
            tests[qid] = (DATA / "lcb_tests" / f"{qid}.json").read_text()
        n = len(json.loads(tests[qid])["inputs"])
        code = extract_code(record["content"])
        passed, info = run_lcb(code, tests[qid], n)
        return passed, info

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(one, records))


JUDGE_SYSTEM = """Decide whether the CANDIDATE ANSWER is correct or incorrect against the OFFICIAL ANSWER.
Note the following points when assessing correctness:
- Numbers should still match when they are the same value written differently, e.g., a
  percentage, a count of percentage points, and the equivalent decimal fraction are the same
  value: 0.675, "67.5%" and "67.5 percentage points" all match. So do different scales
  (thousand, million, bn) and different notations (thousands separators, currency symbols,
  LaTeX markup, and numbers written as words).
- Where the question asks for a particular format (e.g., a percentage, a number of decimal
  places, a unit, a rounding, or an ordering) the CANDIDATE ANSWER must meet it. If the
  question asks for no particular format, accept any equivalent form.
- In cases where the question asks for an ordered list, a title, honorific or article added
  to an entry in the CANDIDATE ANSWER can change where that entry sorts. Accept the ordering
  if it is correct either with those additions or without them.
- Grade the value the CANDIDATE ANSWER finally commits to, and it must commit to one. Values
  reached while working, and alternatives it considers and sets aside, do not count. If it
  offers several values without selecting one, it is incorrect even if one of them is right.
  Hedging is fine as long as one clearly definitive answer is given."""
JUDGE_USER = """Assess whether the following CANDIDATE ANSWER is CORRECT or INCORRECT.
For the CANDIDATE ANSWER to be correct, it must be consistent with the OFFICIAL ANSWER.

The question, for reference only: START QUESTION {question}
END QUESTION

The OFFICIAL ANSWER: {official_answer}
END OFFICIAL ANSWER

BEGIN CANDIDATE ANSWER TO ASSESS
{candidate_answer}
END CANDIDATE ANSWER TO ASSESS

Reply as JSON, with a verdict of CORRECT or INCORRECT."""


def judge(question, answer):
    import httpx
    url, model = os.environ.get("JUDGE_URL"), os.environ.get("JUDGE_MODEL")
    if not (url and model):
        raise SystemExit("aa_lcr needs a judge: set JUDGE_URL (OpenAI-compatible base, e.g. http://host:8001/v1) "
                         "and JUDGE_MODEL (and JUDGE_KEY, JUDGE_EXTRA as JSON, if needed). See tc_bench/README.md.")
    body = {"model": model, "messages": [
        {"role": "system", "content": JUDGE_SYSTEM},
        {"role": "user", "content": JUDGE_USER.format(question=question["meta"]["question"],
                                                       official_answer=question["answer"], candidate_answer=answer)}],
        **json.loads(os.environ.get("JUDGE_EXTRA", "{}"))}
    last = ""
    headers = {"Authorization": f"Bearer {os.environ.get('JUDGE_KEY', 'none')}"}
    for attempt in range(5):
        try:
            response = httpx.post(f"{url}/chat/completions", json=body, headers=headers, timeout=600)
            response.raise_for_status()
            text = response.json()["choices"][0]["message"]["content"] or ""
            verdict = re.findall(r"\b(INCORRECT|CORRECT)\b", text.upper())
            return (verdict[-1] == "CORRECT") if verdict else False, text[-200:]
        except (httpx.HTTPError, KeyError) as error:
            last = str(error)
    return False, f"judge failed: {last}"


# ---------------------------------------------------------------- driver

SIMPLE = {"aime26": grade_math, "hmmt_feb26": grade_math, "hmmt_nov25": grade_math,
          "gpqa_diamond": grade_mcq, "mmlu_pro": grade_mcq, "mmmlu": grade_mcq,
          "realworldqa": grade_realworldqa, "ifbench": grade_ifbench}


def grade_bench(model, bench, workers):
    folder = RUNS / model / bench
    records = {}
    for line in open(folder / "records.jsonl", encoding="utf-8"):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not r.get("error"):
            records[(r["id"], r["seed"])] = split_thinking(r)   # the last stored response per (question, seed)
    records = list(records.values())
    questions = [json.loads(l) for l in open(DATA / f"{bench}.jsonl", encoding="utf-8")]
    by_id = {q["id"]: q for q in questions}

    live = [r for r in records if not truncated(r)]
    verdicts = {}
    if bench == "livecodebench":
        for r, v in zip(live, grade_livecodebench(live, questions, workers)):
            verdicts[(r["id"], r["seed"])] = v
    elif bench == "aa_lcr":
        with ThreadPoolExecutor(max_workers=16) as pool:
            for r, v in zip(live, pool.map(lambda r: judge(by_id[r["id"]], r["content"]), live)):
                verdicts[(r["id"], r["seed"])] = v
    else:
        for r in live:
            verdicts[(r["id"], r["seed"])] = SIMPLE[bench](by_id[r["id"]], r)

    out = []
    for r in records:
        correct, extracted = verdicts.get((r["id"], r["seed"]), (False, None))
        thinking = tokens(r.get("reasoning") or "")
        out.append({"id": r["id"], "seed": r["seed"], "correct": int(bool(correct)), "extracted": extracted,
                    "truncated": truncated(r), "looping": looping(r), "thinking_tokens": thinking,
                    "answer_tokens": max(0, r["completion_tokens"] - thinking), "total_tokens": r["completion_tokens"]})
    with open(folder / "graded.jsonl", "w", encoding="utf-8") as f:
        for g in out:
            f.write(json.dumps(g, ensure_ascii=False, default=str) + "\n")
    expected = BENCHES[bench]["questions"] * json.loads((folder / "run_config.json").read_text())["seeds"]
    accuracy = sum(g["correct"] for g in out) / max(1, len(out))
    print(f"{model:12s} {bench:14s} {len(out):6d}/{expected} responses  accuracy {100 * accuracy:6.2f}%  "
          f"truncated {sum(g['truncated'] for g in out)}  looping {sum(g['looping'] for g in out)}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--benches", default="")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    arguments = parser.parse_args()
    names = [b for b in arguments.benches.split(",") if b] or \
        [b for b in BENCHES if (RUNS / arguments.model / b / "records.jsonl").exists()]
    for bench in names:
        grade_bench(arguments.model, bench, arguments.workers)


if __name__ == "__main__":
    main()
