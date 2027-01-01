"""Made-up inputs for a smoke run without a card (.github/workflows/settle.yml): a tiny random model, sources and earlier questions.

    python chains/ci/make.py model FOLDER           # like Qwen3; "hybrid" like Qwen3.5
    python chains/ci/make.py inputs SOURCES         # and data/long_cal_all.jsonl, data/long_full_all.jsonl, which must not exist yet
"""

import json
from pathlib import Path
import sys
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def model(folder):
    import torch
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    tiny = Qwen3ForCausalLM(Qwen3Config(vocab_size=151936, hidden_size=64, intermediate_size=128, num_hidden_layers=2, head_dim=32, num_attention_heads=2,
                                        num_key_value_heads=1, max_position_embeddings=40960))
    tiny.lm_head.weight.data *= 20
    tiny.to(torch.bfloat16).save_pretrained(folder)
    AutoTokenizer.from_pretrained("Qwen/Qwen3-4B", revision="1cfa9a7208912126459214e8b04321603b3df60c").save_pretrained(folder)


def hybrid(folder):
    """The same for Qwen3.5: three layers of linear attention to one of full attention."""
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForCausalLM, Qwen3_5TextConfig
    torch.manual_seed(0)
    tiny = Qwen3_5ForCausalLM(Qwen3_5TextConfig(vocab_size=248320, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1, head_dim=32,
                                                linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=128, linear_value_head_dim=128, max_position_embeddings=262144,
                                                layer_types=["linear_attention"] * 3 + ["full_attention"], tie_word_embeddings=True,
                                                rope_parameters={"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25, "mrope_interleaved": True, "mrope_section": [2, 1, 1]}))
    tiny.to(torch.bfloat16).save_pretrained(folder)
    AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B", revision="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a").save_pretrained(folder)


def words(tag, k):
    return " ".join(f"{tag}{k}w{n}" for n in range(12))         # no two questions share eight words


def inputs(sources):
    import pandas as pd
    from stopping.long_tasks import CHOICE_SUFFIX, CODE_BANDS, CODE_PREFIX, MATH_BANDS, MATH_SUFFIX, user
    sources = Path(sources)
    for name in ("DeepMath-103K/data", "code_contests/data", "MedQA-USMLE-4-options"):
        (sources / name).mkdir(parents=True)
    pd.DataFrame([{"question": f"{words('dm' + band[:4].replace('_', ''), k)}: what is 40 plus 2?", "final_answer": "42", "difficulty": low}
                  for band, low, _ in MATH_BANDS for k in range(40)]).to_parquet(sources / "DeepMath-103K/data/train.parquet")
    with zipfile.ZipFile(sources / "HARP.jsonl.zip", "w") as archive:
        archive.writestr("HARP.jsonl", "".join(json.dumps({"problem": f"{words('harp' if k < 60 else 'easy', k)}: what is 40 plus 2?", "answer": "42", "contest": "AMC_10", "year": 2001, "level": 4 if k < 60 else 2,
                                                           "multiple_choice_only": False}) + "\n" for k in range(80)))
    tests = lambda xs: {"input": [f"{x}\n" for x in xs], "output": [f"{x + 1}\n" for x in xs]}  # noqa: E731
    pd.DataFrame([{"source": 2, "cf_rating": low + 100, "is_description_translated": False, "input_file": "", "output_file": "", "name": f"{name}{k}",
                   "description": f"{words(name[3:7].replace('+', ''), k)}: print x plus one.", "solutions": {"solution": ["print(int(input()) + 1)\n"], "language": [3]},
                   "public_tests": tests((1, 5)), "private_tests": tests((7, 8, 9)), "generated_tests": tests(range(20, 30))}
                  for name, low, _ in CODE_BANDS for k in range(30)]).to_parquet(sources / "code_contests/data/train.parquet")
    with (sources / "MedQA-USMLE-4-options/phrases_no_exclude_train.jsonl").open("w", encoding="utf-8") as stream:
        for step in ("step1", "step2&3"):
            for k in range(60):
                last = f"both {step[4]} {k}" if k % 2 else "both"          # half of them share a line with each other, as real ones do
                options = {"A": f"no {k}" if k % 2 else "no", "B": f"yes {step[4]} {k}" if k % 2 else "yes", "C": "never", "D": last}
                stream.write(json.dumps({"question": words("mq" + step[4], k) + ": which one?", "options": options, "answer_idx": "B", "meta_info": step}) + "\n")
    Path("data").mkdir(exist_ok=True)
    for name, count in (("long_cal_all", 40), ("long_full_all", 5)):
        with open(f"data/{name}.jsonl", "x", encoding="utf-8") as stream:
            for k in range(count):
                for row in ({"prompt": user(f"{words(name + 'm', k)}: what is 40 plus 2?" + MATH_SUFFIX), "answer": "42", "task": "math_boxed", "part": "dm_5"},
                            {"prompt": user(CODE_PREFIX + f"{words(name + 'p', k)}: print x plus one."), "answer": "", "task": "code_io", "part": "cf_1",
                             "tests": [{"input": f"{x}\n", "output": f"{x + 1}\n"} for x in (1, 5)]},
                            {"prompt": user(f"{words(name + 'q', k)}: which one?\n\nA. no\nB. yes{CHOICE_SUFFIX}"), "answer": "B", "task": "multiple_choice", "part": "medqa"}):
                    stream.write(json.dumps(dict(row, source="made up")) + "\n")


if __name__ == "__main__":
    {"model": model, "hybrid": hybrid, "inputs": inputs}[sys.argv[1]](sys.argv[2])
