"""Is the pinned, amplified target itself sound where the prompted model wants to close and the base does not?

    python analysis/generalization/pin_target.py --round r6 --adapter gate_a2/step50 --open     # its unclosed replies
    python analysis/generalization/pin_target.py --round r5 --adapter v1_a2/step50 --count 40   # training replies

At such a place the pin leaves almost all probability to the tokens other than </think>, and their order comes from the
prompted model's rare alternatives, sharpened by a. Prints the most likely tokens there under the base, the prompted base
and the target, and per target (a:close:cap) how much of the target sits on tokens the base finds very unlikely ("stray").
"""

import argparse
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from distill import Traces, target  # noqa: E402
from stopping.online_common import MODEL  # noqa: E402


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--round", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--open", action="store_true", help="unclosed replies instead of closed ones")
    parser.add_argument("--arm", default="v1_direct")
    parser.add_argument("--targets", default="2:base:inf,1:prompt:inf,2:prompt:inf,2:prompt:2", help="a:close:cap,...")
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--max-length", type=int, default=2500)
    parser.add_argument("--show", type=int, default=6, help="how many places to print in full")
    parser.add_argument("--device", default="cpu")
    arguments = parser.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    traces = Traces(tokenizer, arguments.device)
    folder = ROOT / "runs/prompt_screen" / arguments.round
    asked = [json.loads(line) for line in (folder / "arms.jsonl").open(encoding="utf-8")]
    rows = []
    for line in (folder / "gen/rollouts.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        row = asked[r["question_id"]]
        if ((row.get("adapter") or "").endswith(arguments.adapter) and r["closed"] != arguments.open
                and (r["finished"] or arguments.open) and len(r["token_ids"]) <= arguments.max_length):
            rows.append((row["qid"], r))
    rows.sort(key=lambda t: len(t[1]["token_ids"]) if arguments.open else hash(t[0]) % 1000003)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(arguments.device).eval()
    strengths, close = arguments.targets.split(","), traces.close_id
    shown, tokens, places, stray, inside = 0, 0, 0, {a: 0.0 for a in strengths}, {a: 0.0 for a in strengths}

    def top(log_p):
        value, index = log_p.exp().topk(5)
        return "  ".join(f"{tokenizer.decode([i])!r} {v:.3f}" for v, i in zip(value.tolist(), index.tolist()))

    for qid, r in rows[:arguments.count]:
        reply = traces.reply(r)
        reply = reply[:r["thinking_tokens"]] if r["closed"] else reply

        def logs(prompt):
            ids = torch.tensor([prompt + reply], device=arguments.device)
            hidden = model.model(ids).last_hidden_state[0, len(prompt) - 1:-1]
            return F.log_softmax(model.lm_head(hidden).float(), -1)

        log_0, log_c = logs(traces.prompt(r)), logs(traces.prompt(r, arguments.arm))
        q0, qc = log_0[:, close].exp(), log_c[:, close].exp()
        wants = (qc > 0.2) & (q0 < 0.5 * qc)
        tokens, places = tokens + len(reply), places + int(wants.sum())
        thinking = torch.ones(len(reply), dtype=torch.bool, device=arguments.device)
        goals = {}
        for name in strengths:
            a, keep, cap = name.split(":")
            goals[name] = target(log_0, log_c, float(a), close, thinking, keep, cap=float(cap))
        unlikely = log_0 < -6.9                                             # below 0.001 under the base
        for a, goal in goals.items():
            mass = (goal.exp() * unlikely).sum(-1) - goal[:, close].exp() * unlikely[:, close]     # closing is no stray token
            stray[a] += mass[wants].sum().item()
            inside[a] += mass[~wants].sum().item()
        for k in wants.nonzero()[:, 0].tolist():
            if shown < arguments.show:
                shown += 1
                text = tokenizer.decode(reply[max(0, k - 16):k]).replace("\n", "\\n")
                print(f"\n{qid} at {k} of {len(reply)}: ...{text[-70:]} -> wrote {tokenizer.decode(reply[k:k + 1])!r}")
                print("  base          ", top(log_0[k]))
                print("  prompted      ", top(log_c[k]))
                for a, goal in goals.items():
                    print(f"  {a:14s}", top(goal[k]), flush=True)
    print(f"\n{min(len(rows), arguments.count)} replies, {tokens} thinking tokens, {places} places where the prompted model "
          "wants to close (>0.2) and the base much less")
    for a in strengths:
        print(f"{a:14s} stray mass of the target per place {stray[a] / max(1, places):.3f}, elsewhere per token "
              f"{inside[a] / max(1, tokens - places):.5f}")


if __name__ == "__main__":
    main()
