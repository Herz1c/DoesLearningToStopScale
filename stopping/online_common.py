"""What the two online candidates for long reasoning share (PREREGISTRATION.md, "Next method on the test bed").

    python stopping/online_common.py --data data/long_cal_all.jsonl --cal runs/4b_long_cal --out runs/4b_online

--prepare (the command above) writes, once, before either candidate trains:

    split.json            the selection set (one sixth of each domain of the calibration questions, seed 0) and the
                          training questions; per-domain caps for candidate B; per-question base statistics
    selection.jsonl       the selection questions as a data file for stopping/long_rollouts.py
    sel_base/rollouts.jsonl  the base model's two calibration rollouts of those questions, renumbered to the lines
                          of selection.jsonl, so stopping/long_validate.py compares a checkpoint with them

Base statistics per question come from the base model's two calibration rollouts: p0 = share right (right = the
strict grade and not capped), b = mean thinking of the right ones (of both when neither is right), and the mean
thinking of both. The cap of a domain is the share of thinking that lies after the settled point in its usable
calibration rollouts (the "after settled" column of stopping/readouts.py --report, by domain).

The rest is used by stopping/train_laser.py and stopping/train_online_dpo.py: a generation engine that answers with
the current adapter and grades at once (programs included: stopping/long_tasks.py retries doubtful verdicts one at a
time), the "readable" test, and log-probabilities of long sequences with the output layer in chunks.
"""

import argparse
import collections
import json
import os
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation import chat  # noqa: E402
from stopping.long_validate import domain_of  # noqa: E402
from stopping.readouts import read, settled  # noqa: E402

MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen3-4B")
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0}     # the validation sampling
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
LORA = {"r": 16, "lora_alpha": 32, "lora_dropout": 0.05}
# Registered counts for the 962 calibration questions (mathematics 250, choice 250, code 233, constraint 129,
# tool 100). Any other pool (a plumbing test) sets apart a sixth of each domain, rounded down.
SELECTION = {"math": 42, "choice": 42, "code": 39, "constraint": 21, "tool": 16}
CAL_SIZES = {"math": 250, "choice": 250, "code": 233, "constraint": 129, "tool": 100}


def load(path):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return [dict(row, question_id=k) for k, row in enumerate(rows)]


def right(r):
    return bool(r["correct"]) and bool(r["finished"])


def split(rows, seed=0):
    """(selection ids, training ids): one sixth of each domain, drawn with the seed."""
    by = collections.defaultdict(list)
    for r in rows:
        by[domain_of(r)].append(r["question_id"])
    sizes = {d: len(ids) for d, ids in by.items()}
    registered = sizes == CAL_SIZES
    rng, selection = random.Random(seed), []
    for d in sorted(by):
        count = SELECTION[d] if registered else len(by[d]) // 6
        selection += rng.sample(sorted(by[d]), count)
    chosen = set(selection)
    return sorted(selection), sorted(q for q in (r["question_id"] for r in rows) if q not in chosen), registered


def base_stats(cal, domains):
    """question id -> {domain, p0, b, thinking} from the calibration rollouts; `domains`: question id -> domain."""
    table = collections.defaultdict(list)
    for r in read(cal, "rollouts*.jsonl"):
        table[r["question_id"]].append(r)
    stats = {}
    for q, group in table.items():
        good = [r["thinking_tokens"] for r in group if right(r)]
        every = [r["thinking_tokens"] for r in group]
        stats[q] = {"domain": domains[q], "p0": len(good) / len(group),
                    "b": sum(good or every) / len(good or every), "thinking": sum(every) / len(every)}
    return stats


def caps(cal, domains):
    """domain -> share of thinking after the settled point in usable calibration rollouts (0..1). `domains` maps a
    question id to its domain (readout rows do not carry the data file's domain field)."""
    groups = collections.defaultdict(list)
    for r in read(cal, "readouts*.jsonl"):
        if r["closed"] and r["cuts"] and all(r["cuts"][-1]["right"]):
            groups[domains[r["question_id"]]].append(r)
    table = {}
    for d, usable in groups.items():
        think = sum(r["thinking_tokens"] for r in usable) or 1
        table[d] = sum(r["thinking_tokens"] - settled(r["cuts"])[0] for r in usable) / think
    return table


def prepare(data, cal, out, seed=0):
    rows = load(data)
    selection, training, registered = split(rows, seed)
    domains = {r["question_id"]: domain_of(r) for r in rows}
    stats = base_stats(cal, domains)
    missing = [q for q in selection + training if q not in stats]
    if missing:
        raise SystemExit(f"{len(missing)} questions have no calibration rollouts in {cal} (e.g. {missing[:5]})")
    out.mkdir(parents=True, exist_ok=True)
    renumber = {q: k for k, q in enumerate(selection)}
    (out / "selection.jsonl").write_text("".join(
        json.dumps({k: v for k, v in rows[q].items() if k != "question_id"} | {"calibration_id": q}) + "\n"
        for q in selection), encoding="utf-8")
    (out / "sel_base").mkdir(exist_ok=True)
    base_rows = [dict(r, question_id=renumber[r["question_id"]], calibration_id=r["question_id"])
                 for r in read(cal, "rollouts*.jsonl") if r["question_id"] in renumber]
    for r in base_rows:
        r.pop("token_ids", None)
    (out / "sel_base" / "rollouts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in base_rows), encoding="utf-8")
    table = caps(cal, domains)
    (out / "split.json").write_text(json.dumps({
        "data": str(data), "calibration": str(cal), "seed": seed, "registered_counts": registered,
        "selection": selection, "training": training, "caps": table,
        "base": {str(q): s for q, s in stats.items()}}, indent=1))
    count = collections.Counter(domain_of(rows[q]) for q in selection)
    print(f"selection {len(selection)} {dict(sorted(count.items()))}, training {len(training)}"
          f"{'' if registered else ' (not the registered pool: a sixth per domain)'}")
    print("caps (share of thinking after the settled point): "
          + ", ".join(f"{d} {100 * v:.1f}%" for d, v in sorted(table.items())))


def load_split(out):
    s = json.loads((Path(out) / "split.json").read_text())
    s["base"] = {int(q): v for q, v in s["base"].items()}
    return s


# ---- generation and grading ------------------------------------------------------------------------------------

def readable(row, answer, closed, finished):
    """False when an answer that came to its end cannot be read at all: the thinking was never closed, or the part
    after it lacks what the task's grader reads (math: a \\boxed{}; code: a code block; multiple choice: a
    "Final answer:" line). Instructions and function calls are always readable when the thinking closed."""
    if not finished:
        return True                     # capped: wrong, not unreadable
    if not closed or not answer.strip():
        return False
    task = row["task"]
    if task in ("math_boxed",):
        return "\\boxed" in answer
    if task in ("code_io",):
        from stopping.long_tasks import BLOCK
        return bool(BLOCK.findall(answer))
    if task == "multiple_choice":
        return "final answer" in answer.lower()
    return True


class Engine:
    """vLLM on part of the card, answering with the newest adapter (or none) and grading the answers at once."""

    def __init__(self, max_tokens, memory, seed, max_seqs=128):
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        from transformers import AutoTokenizer
        from vllm import LLM
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL)
        self.close_id = chat.think_ids(self.tokenizer)[1]
        self.end_id = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.max_tokens, self.seed, self.calls = max_tokens, seed, 0
        self.llm = LLM(model=MODEL, enable_prefix_caching=True, gpu_memory_utilization=memory, seed=seed,
                       max_model_len=max_tokens + 8192, max_num_seqs=max_seqs, enable_lora=True,
                       max_lora_rank=LORA["r"], max_loras=1, max_cpu_loras=2, **chat.engine_options(MODEL))

    def answer(self, questions, samples, adapter=None, seed=0):
        """[question row] -> [record] (samples per question, in order), graded."""
        from vllm import SamplingParams
        from vllm.lora.request import LoRARequest
        from stopping.grading import grade
        self.calls += 1
        lora = LoRARequest(f"a{self.calls}", self.calls, str(Path(adapter).resolve())) if adapter else None
        prompts = [chat.prompt_ids(self.tokenizer, q["prompt"]) for q in questions]
        params = [SamplingParams(**SAMPLING, n=samples, max_tokens=self.max_tokens, seed=seed + q["question_id"])
                  for q in questions]
        results = self.llm.generate([{"prompt_token_ids": p} for p in prompts], params, lora_request=lora, use_tqdm=False)
        records = []
        for q, prompt, result in zip(questions, prompts, results):
            for k, o in enumerate(result.outputs):
                ids = list(o.token_ids)
                closed = self.close_id in ids
                text = self.tokenizer.decode(ids, skip_special_tokens=True)
                finished = o.finish_reason == "stop"
                answer = text.split("</think>")[-1] if closed else ""
                records.append({"question_id": q["question_id"], "sample": k, "task": q["task"],
                                "domain": domain_of(q), "prompt_ids": prompt, "token_ids": ids, "tokens": len(ids),
                                "closed": closed, "finished": finished,
                                "thinking_tokens": ids.index(self.close_id) + 1 if closed else len(ids),
                                "readable": readable(q, answer, closed, finished), "text": text, "row": q})
        verdicts = grade([(r["row"], chat.whole_reply(self.tokenizer, r["text"])) for r in records])
        for r, (strict, knows) in zip(records, verdicts):
            r["correct"], r["knows"] = bool(strict), bool(knows)
        return records


def completion(record, end_id):
    """The answer's token ids as trained: an answer that came to its end also ends with <|im_end|>."""
    ids = list(record["token_ids"])
    if record["finished"] and (not ids or ids[-1] != end_id):
        ids.append(end_id)
    return ids


# ---- the trained model -----------------------------------------------------------------------------------------

def trained_model(device, adapter=None):
    """The base model with a LoRA (new, or continued from `adapter`), gradient checkpointing on."""
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    if adapter:
        return PeftModel.from_pretrained(model, str(adapter), is_trainable=True)
    return get_peft_model(model, LoraConfig(**LORA, target_modules=TARGETS, task_type="CAUSAL_LM"))


def logprob(model, ids, prompt_length, coefficient=None):
    """Sum of the log-probabilities of the completion tokens. With `coefficient` the gradient of
    coefficient * that sum is added to the parameters (output layer in chunks, as in stopping/train_long.py);
    without it nothing is kept for a backward pass. Returns the sum as a number."""
    import torch
    import torch.nn.functional as F
    from stopping.train_long import LOSS_CHUNK, head_backward, hidden_states
    targets = ids[0, prompt_length:]
    if coefficient is None:
        with torch.no_grad():
            base, hidden = hidden_states(model, ids)
            states, total = hidden[prompt_length - 1:-1], 0.0
            for start in range(0, states.shape[0], LOSS_CHUNK):
                logits = base.lm_head(states[start:start + LOSS_CHUNK]).float()
                total += F.log_softmax(logits, -1).gather(1, targets[start:start + LOSS_CHUNK, None]).sum().item()
            return total
    base, hidden = hidden_states(model, ids)
    part = lambda logits, start: (F.log_softmax(logits, -1)  # noqa: E731
                                  .gather(1, targets[start:start + LOSS_CHUNK, None]).sum())
    return head_backward(base, hidden[prompt_length - 1:-1], part, coefficient)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="The calibration questions")
    parser.add_argument("--cal", type=Path, required=True, help="The calibration run (rollouts and readouts)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    arguments = parser.parse_args()
    prepare(arguments.data, arguments.cal, arguments.out, arguments.seed)


if __name__ == "__main__":
    main()
