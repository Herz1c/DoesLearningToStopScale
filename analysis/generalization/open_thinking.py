"""Why some replies of a distilled model end without closing the thinking: at the places where the reply gives its answer
inside the thinking, the probability of </think> and of the end-of-reply token under the base model and under the student.

    python analysis/generalization/open_thinking.py --adapter gate_code2/step50 --rounds r6,r7 --count 8     # CPU is enough
"""

import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evaluation import chat  # noqa: E402
from stopping.online_common import MODEL  # noqa: E402


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--rounds", required=True)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=3500)
    parser.add_argument("--device", default="cpu")
    arguments = parser.parse_args()
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    close, end = chat.think_ids(tokenizer)[1], tokenizer.convert_tokens_to_ids("<|im_end|>")
    replies = []
    for name in arguments.rounds.split(","):
        folder = ROOT / "runs/prompt_screen" / name
        asked = [json.loads(line) for line in (folder / "arms.jsonl").open(encoding="utf-8")]
        for line in (folder / "gen/rollouts.jsonl").open(encoding="utf-8"):
            r = json.loads(line)
            row = asked[r["question_id"]]
            if (row.get("adapter") or "").endswith(arguments.adapter) and not r["closed"]:
                replies.append((row["qid"], row["arm"], r))
    replies.sort(key=lambda t: (not t[2]["finished"], len(t[2]["token_ids"])))
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(arguments.device).eval()
    model = PeftModel.from_pretrained(model, str(ROOT / "checkpoints/distill" / arguments.adapter)).eval()
    for qid, arm, r in replies[:arguments.count]:
        prompt, reply = chat.prompt_ids(tokenizer, r["prompt"]), list(r["token_ids"])
        if r["finished"] and reply[-1] != end:
            reply.append(end)
        reply = reply[:arguments.max_length]
        ids = torch.tensor([prompt + reply], device=arguments.device)

        def probabilities():
            hidden = model.get_base_model().model(ids).last_hidden_state[0, len(prompt) - 1:-1]
            return torch.cat([torch.softmax(model.get_base_model().lm_head(h).float(), -1)[:, [close, end]]
                              for h in hidden.split(256)])

        student = probabilities()
        with model.disable_adapter():
            base = probabilities()
        print(f"\n{qid} | {arm} | {len(r['token_ids'])} tokens, {'ended' if r['finished'] else 'ran out'}")
        most = torch.maximum(base, student).max(-1).values
        for k in sorted(most.topk(6).indices.tolist()):
            text = tokenizer.decode(reply[max(0, k - 14):k]).replace("\n", "\\n")
            print(f"  at {k:5d} </think> base {base[k, 0]:.3f} student {student[k, 0]:.3f} | end base {base[k, 1]:.3f} "
                  f"student {student[k, 1]:.3f} | wrote {tokenizer.decode(reply[k:k + 1])!r} after ...{text[-60:]}", flush=True)


if __name__ == "__main__":
    main()
