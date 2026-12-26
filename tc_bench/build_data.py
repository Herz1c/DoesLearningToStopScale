"""Downloads the benchmarks at fixed revisions and writes one question file per benchmark: data/<bench>.jsonl.

    python tc_bench/build_data.py [--only aime26,gpqa_diamond]

Each line: {"id", "messages" (OpenAI chat format), "answer", "meta"}. LiveCodeBench test cases go to
data/lcb_tests/<id>.json (they are large). Revisions are the last ones published on or before 2026-09-22, the date
of the ThinkingCap post, so the questions are the ones BottleCap could have used. GPQA is gated: accept its terms
on Hugging Face and set HF_TOKEN.

Prompts follow each benchmark's own harness where it has one (MathArena, LiveCodeBench, IFBench, AA-LCR,
RealWorldQA's built-in instruction); multiple-choice sets use the simple-evals template. BottleCap does not
publish its prompts.
"""

import argparse
import base64
import csv
import io
import json
import pickle
import random
import sys
import unicodedata
import zipfile
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BENCHES, DATA  # noqa: E402

REVISIONS = {
    "MathArena/aime_2026": "d2de22f3c656b4f56cf8981212186377d1e23bc3",
    "MathArena/hmmt_feb_2026": "02fba4f74d8e68e73e66a02d540fd979c05c274c",
    "MathArena/hmmt_nov_2025": "118dbfb45c4c9467c672268ed55166642897aa46",
    "Idavidrein/gpqa": None,        # gated; last change 2026-09-21, so main is the pre-post version (recorded below)
    "livecodebench/code_generation_lite": "0fe84c3912ea0c4d4a78037083943e8f0c4dd505",
    "TIGER-Lab/MMLU-Pro": "b189ec765aa7ed75c8acfea42df31fdae71f97be",
    "openai/MMMLU": "325a01dc3e173cac1578df94120499aaca2e2504",
    "allenai/IFBench_test": "2e8a48de45ff3bf41242f927254ca81b59ca3ae2",
    "xai-org/RealworldQA": "17e7f75e092e47169732462ea3cdfebe911105dd",
    "ArtificialAnalysis/AA-LCR": "9a77ef56b717057ade24ceab4d273712a0b4f19e",   # v1.1 (2026-09-04)
}
# "LiveCodeBench v6 (175)": the problems new in release v6 (lcb_runner version_tag "v6" = test6.jsonl, contests
# 2025-01-04 to 2025-04-06) - exactly 175. The cumulative release_v6 has 1,055; its 2025-02..05 window has 131.
LCB_FILES = ["test6.jsonl"]
MMMLU_SAMPLE, MMMLU_SEED = 10000, 0         # BottleCap: a 10,000-question random sample, seed not published

# simple-evals (openai/simple-evals) multiple-choice template, generalised to N options.
MCQ_TEMPLATE = ("Answer the following multiple choice question. The last line of your response should be of the "
                "following format: 'Answer: $LETTER' (without quotes) where LETTER is one of {letters}. Think step "
                "by step before answering.\n\n{question}\n\n{options}")
# LiveCodeBench lcb_runner/prompts/code_generation.py, chat models.
LCB_SYSTEM = ("You are an expert Python programmer. You will be given a question (problem specification) and will "
              "generate a correct Python program that matches the specification and passes all tests.")
LCB_WITH_STARTER = ("You will use the following starter code to write the solution to the problem and enclose your "
                    "code within delimiters.")
LCB_WITHOUT_STARTER = ("Read the inputs from stdin solve the problem and write the answer to stdout (do not directly "
                       "test on the sample inputs). Enclose your code within delimiters as follows. Ensure that when "
                       "the python program runs, it reads the inputs, runs the algorithm and writes output to STDOUT.")
# AA-LCR README (v1.1)
LCR_TEMPLATE = ("BEGIN INPUT DOCUMENTS\n\n{documents_text}\n\nEND INPUT DOCUMENTS\n\nAnswer the following question "
                "using the input documents provided above.\n\nSTART QUESTION\n\n{question}\n\nEND QUESTION\n")


def fetch(repo, filename):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo, filename, repo_type="dataset", revision=REVISIONS[repo])


def parquet(repo, filename):
    import pandas as pd
    return pd.read_parquet(fetch(repo, filename)).to_dict("records")


def user(text):
    return [{"role": "user", "content": text}]


def mcq(question, options):
    letters = "ABCDEFGHIJ"[:len(options)]
    body = "\n".join(f"{l}) {o}" for l, o in zip(letters, options))
    return MCQ_TEMPLATE.format(letters=letters, question=question.strip(), options=body), letters


def math_bench(repo, instruction):
    rows = parquet(repo, "data/train-00000-of-00001.parquet")
    # MathArena runner: prompt = instruction + "\n\n" + problem
    return [{"id": str(r["problem_idx"]), "messages": user(f"{instruction}\n\n{r['problem']}"),
             "answer": str(r["answer"]), "meta": {}} for r in rows]


def aime26():
    return math_bench("MathArena/aime_2026",
                      "Put your final answer within \\boxed{}.\nThe answer is an integer between 0 and 999 inclusive.")


def hmmt_feb26():
    return math_bench("MathArena/hmmt_feb_2026", "Put your final answer within \\boxed{}.")


def hmmt_nov25():
    return math_bench("MathArena/hmmt_nov_2025", "Put your final answer within \\boxed{}.")


def gpqa_diamond():
    from huggingface_hub import HfApi
    path = fetch("Idavidrein/gpqa", "gpqa_diamond.csv")
    print(f"  gpqa revision: {HfApi().dataset_info('Idavidrein/gpqa').sha}")
    out = []
    with open(path, encoding="utf-8") as f:
        for i, row in enumerate(csv.DictReader(f)):
            options = [row["Correct Answer"], row["Incorrect Answer 1"], row["Incorrect Answer 2"],
                       row["Incorrect Answer 3"]]
            order = list(range(4))
            random.Random(f"gpqa/{i}").shuffle(order)      # one fixed order per question, the same for all models
            prompt, letters = mcq(row["Question"], [options[j].strip() for j in order])
            out.append({"id": row.get("Record ID") or str(i), "messages": user(prompt),
                        "answer": letters[order.index(0)], "meta": {"letters": letters}})
    return out


def livecodebench():
    out, tests_dir = [], DATA / "lcb_tests"
    tests_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for name in LCB_FILES:
        with open(fetch("livecodebench/code_generation_lite", name), encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                date = row["contest_date"][:10]
                counts[date[:7]] = counts.get(date[:7], 0) + 1
                public = json.loads(row["public_test_cases"])
                private = row["private_test_cases"]
                try:
                    private = json.loads(private)
                except json.JSONDecodeError:   # lcb_runner's own decoding of the compressed private tests
                    private = json.loads(pickle.loads(zlib.decompress(base64.b64decode(private.encode("utf-8")))))
                tests = public + private
                metadata = json.loads(row.get("metadata") or "{}")
                (tests_dir / f"{row['question_id']}.json").write_text(json.dumps({
                    "inputs": [t["input"] for t in tests], "outputs": [t["output"] for t in tests],
                    "fn_name": metadata.get("func_name")}))
                prompt = f"### Question:\n{row['question_content']}\n\n"
                if row["starter_code"]:
                    prompt += f"### Format: {LCB_WITH_STARTER}\n```python\n{row['starter_code']}\n```\n\n"
                else:
                    prompt += f"### Format: {LCB_WITHOUT_STARTER}\n```python\n# YOUR CODE HERE\n```\n\n"
                prompt += "### Answer: (use the provided format with backticks)\n\n"
                out.append({"id": row["question_id"],
                            "messages": [{"role": "system", "content": LCB_SYSTEM}, *user(prompt)],
                            "answer": None, "meta": {"difficulty": row["difficulty"], "date": date,
                                                     "platform": row["platform"], "tests": len(tests)}})
    print(f"  livecodebench v6 problems per month: {dict(sorted(counts.items()))}")
    return out


def mmlu_pro():
    out = []
    for r in parquet("TIGER-Lab/MMLU-Pro", "data/test-00000-of-00001.parquet"):
        prompt, letters = mcq(r["question"], list(r["options"]))
        out.append({"id": str(r["question_id"]), "messages": user(prompt), "answer": r["answer"],
                    "meta": {"category": r["category"], "letters": letters}})
    return out


def mmmlu():
    from huggingface_hub import list_repo_files
    files = sorted(f for f in list_repo_files("openai/MMMLU", repo_type="dataset", revision=REVISIONS["openai/MMMLU"])
                   if f.startswith("test/mmlu_") and f.endswith(".csv"))
    pool = []
    for name in files:
        language = name.removeprefix("test/mmlu_").removesuffix(".csv")
        with open(fetch("openai/MMMLU", name), encoding="utf-8") as f:
            for i, row in enumerate(csv.DictReader(f)):
                pool.append((language, i, row))
    print(f"  mmmlu pool: {len(pool)} questions in {len(files)} languages")
    out = []
    for language, i, row in random.Random(MMMLU_SEED).sample(pool, MMMLU_SAMPLE):
        prompt, letters = mcq(row["Question"], [row[l] for l in "ABCD"])
        out.append({"id": f"{language}/{i}", "messages": user(prompt), "answer": row["Answer"].strip(),
                    "meta": {"language": language, "subject": row.get("Subject"), "letters": letters}})
    return out


def ifbench():
    out = []
    for r in parquet("allenai/IFBench_test", "data/train-00000-of-00001.parquet"):
        # Parquet turns the per-instruction kwargs into structs with every key; the checkers want only the set ones.
        kwargs = [{k: v for k, v in (kw or {}).items() if v is not None} for kw in r["kwargs"]]
        out.append({"id": str(r["key"]), "messages": user(r["prompt"]), "answer": None,
                    "meta": {"instruction_id_list": list(r["instruction_id_list"]), "kwargs": kwargs,
                             "prompt": r["prompt"]}})
    return out


def realworldqa():
    out = []
    for name in ("data/test-00000-of-00002.parquet", "data/test-00001-of-00002.parquet"):
        for r in parquet("xai-org/RealworldQA", name):
            image = r["image"]["bytes"]
            kind = "png" if image[:8] == b"\x89PNG\r\n\x1a\n" else "jpeg"
            url = f"data:image/{kind};base64,{base64.b64encode(image).decode()}"
            content = [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": r["question"]}]
            out.append({"id": str(len(out)), "messages": [{"role": "user", "content": content}],
                        "answer": str(r["answer"]).strip(), "meta": {}})
    return out


def aa_lcr():
    repo = "ArtificialAnalysis/AA-LCR"
    with open(fetch(repo, "AA-LCR_Dataset.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    archive = zipfile.ZipFile(fetch(repo, "extracted_text/AA-LCR_extracted-text.zip"))
    names = {}
    for info in archive.infolist():
        name = info.filename
        if not info.flag_bits & 0x800:      # UTF-8 names stored without the UTF-8 flag: zipfile read them as cp437
            try:
                name = name.encode("cp437").decode("utf-8")
            except UnicodeError:
                pass
        parts = Path(name).parts
        if len(parts) >= 3:
            key = tuple(unicodedata.normalize("NFC", part) for part in parts[-3:])
            names[key] = info.filename          # (category, set id, file) -> entry inside the zip
    out = []
    for r in rows:
        docs = []
        for filename in r["data_source_filenames"].split(";"):
            key = tuple(unicodedata.normalize("NFC", part)
                        for part in (r["document_category"], r["document_set_id"], filename))
            docs.append(archive.read(names[key]).decode("utf-8"))
        documents_text = "\n\n".join(f"BEGIN DOCUMENT {i + 1}:\n{d}\nEND DOCUMENT {i + 1}" for i, d in enumerate(docs))
        prompt = LCR_TEMPLATE.format(documents_text=documents_text, question=r["question"])
        out.append({"id": str(r.get("question_id") or len(out)), "messages": user(prompt), "answer": r["answer"],
                    "meta": {"question": r["question"], "category": r["document_category"]}})
    return out


BUILDERS = {name: globals()[name] for name in BENCHES}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default="", help="comma-separated benchmarks (default: all)")
    arguments = parser.parse_args()
    names = [n for n in arguments.only.split(",") if n] or list(BUILDERS)
    DATA.mkdir(parents=True, exist_ok=True)
    failed = []
    for name in names:
        try:
            rows = BUILDERS[name]()
        except Exception as error:      # one missing dataset (e.g. GPQA without a token) must not stop the rest
            print(f"{name}: FAILED - {type(error).__name__}: {error}")
            failed.append(name)
            continue
        with open(DATA / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        expected = BENCHES[name]["questions"]
        note = "" if len(rows) == expected else f"   <-- BottleCap used {expected}"
        print(f"{name}: {len(rows)} questions{note}")
    if failed:
        print(f"FAILED: {', '.join(failed)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
