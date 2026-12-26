"""Turns τ²-bench and Terminal-Bench (Harbor) outputs into runs/<model>/<bench>/graded.jsonl, the format report.py reads.

    python tc_bench/collect_agentic.py tau2   --model base  <tau2 result .json> [more .json ...]
    python tc_bench/collect_agentic.py tbench --model base  <harbor job directory>

One line per (task, trial): correct = reward 1 (τ²: pass^1 = mean reward; Terminal-Bench: the verifier's reward),
thinking tokens = the reasoning text of every agent turn, tokenised; total = the agent's completion tokens over
all turns. "Truncated" here means the run ended without a verdict (τ²: termination by error/too many steps;
Harbor: an exception such as the agent timeout), which scores 0 as in the post.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import AGENTIC, RUNS  # noqa: E402
from grade import tokens  # noqa: E402


def write(model, bench, rows):
    folder = RUNS / model / bench
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "graded.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    (folder / "run_config.json").write_text(json.dumps({"seeds": AGENTIC[bench]["seeds"]}))
    n = len(rows)
    print(f"{model} {bench}: {n} runs, accuracy {100 * sum(r['correct'] for r in rows) / max(1, n):.2f}%, "
          f"{sum(r['truncated'] for r in rows)} without a verdict")


def tau2(model, files):
    rows = []
    for path in files:
        data = json.loads(Path(path).read_text())
        domain = data.get("info", {}).get("environment_info", {}).get("domain_name") or Path(path).stem
        for sim in data["simulations"]:
            thinking = completion = 0
            for message in sim.get("messages", []):
                if message.get("role") != "assistant":
                    continue
                raw = (message.get("raw_data") or {}).get("choices", [{}])[0].get("message", {})
                thinking += tokens(raw.get("reasoning_content") or raw.get("reasoning") or "")
                completion += (message.get("usage") or {}).get("completion_tokens") or 0
            reward = (sim.get("reward_info") or {}).get("reward")
            ended = str(sim.get("termination_reason", ""))
            rows.append({"id": f"{domain}/{sim['task_id']}", "seed": sim.get("trial", 0),
                         "correct": int(reward is not None and reward >= 1 - 1e-6),
                         "truncated": reward is None or any(w in ended for w in ("error", "max_steps", "too_many")),
                         "looping": False, "thinking_tokens": thinking,
                         "answer_tokens": max(0, completion - thinking), "total_tokens": completion})
    write(model, "tau2", rows)


def tbench(model, job_dir):
    rows, attempts = [], {}
    for result_path in sorted(Path(job_dir).glob("*/result.json")):
        result = json.loads(result_path.read_text())
        task = result["task_name"]
        seed = attempts[task] = attempts.get(task, -1) + 1
        rewards = (result.get("verifier_result") or {}).get("rewards") or {}
        reward = rewards.get("reward")
        thinking = completion = 0
        for trajectory in result_path.parent.rglob("trajectory*.json"):
            try:
                steps = json.loads(trajectory.read_text()).get("steps", [])
            except (json.JSONDecodeError, AttributeError):
                continue
            for step in steps:
                thinking += tokens(step.get("reasoning_content") or "")
                completion += ((step.get("metrics") or {}).get("completion_tokens") or 0)
        if not completion:
            completion = (result.get("agent_result") or {}).get("n_output_tokens") or 0
        rows.append({"id": task, "seed": seed, "correct": int(reward is not None and float(reward) >= 1 - 1e-6),
                     "truncated": result.get("exception_info") is not None and reward is None,
                     "looping": False, "thinking_tokens": thinking,
                     "answer_tokens": max(0, completion - thinking), "total_tokens": completion,
                     "exception": (result.get("exception_info") or {}).get("exception_type")})
    write(model, "tbench2.1", rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["tau2", "tbench"])
    parser.add_argument("--model", required=True)
    parser.add_argument("paths", nargs="+")
    arguments = parser.parse_args()
    if arguments.kind == "tau2":
        tau2(arguments.model, arguments.paths)
    else:
        tbench(arguments.model, arguments.paths[0])


if __name__ == "__main__":
    main()
