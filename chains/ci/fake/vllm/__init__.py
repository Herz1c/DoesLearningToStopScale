"""A stand-in for vLLM on a machine without a card (.github/workflows/settle.yml): the same calls as stopping/settle_common.py makes, answered with
made-up reasoning. It shows that the scheduler and the scripts work together. Nothing it writes is a result."""

import random
import time
from types import SimpleNamespace

from vllm.sampling_params import SamplingParams  # noqa: F401


class Engine:
    def __init__(self, model, tokenizer, longest):
        from transformers import AutoTokenizer
        self.tokenizer, self.longest, self.trained, self.waiting = AutoTokenizer.from_pretrained(tokenizer), longest, "merged" in str(model), []
        self.close = self.tokenizer.convert_tokens_to_ids("</think>")

    def add_request(self, number, prompt, params):
        assert isinstance(number, str) and len(prompt["prompt_token_ids"]) < self.longest, "vLLM would refuse this request"
        self.waiting.append((number, prompt["prompt_token_ids"], params))

    def step(self):
        time.sleep(0.05)
        now, self.waiting = self.waiting[:4], self.waiting[4:]
        return [self.reply(*x) for x in now]

    def reply(self, number, prompt, params):
        text, rng = self.tokenizer.decode(prompt), random.Random(params.seed if params.seed is not None else len(prompt))
        kind = "math" if "Put your final answer" in text else "choice" if "correct option" in text or "multiple choice" in text else "code"
        program = lambda right: f"print(int(input()) + {1 if right else 2})\n"  # noqa: E731
        right = rng.random() < 0.8
        answer = {"math": f"So it is \\boxed{{{42 if right else 41}}}.", "choice": f"Because.\nFinal answer: {'B' if right else 'C'}", "code": f"Here:\n```python\n{program(right)}```"}[kind]
        if params.seed is None and params.temperature == 0:
            out = {"math": "42}$" if right else "7}", "choice": " B" if right else " C", "code": program(right)}[kind]
        elif self.close in prompt:
            out = answer + "<|im_end|>"
        else:
            size = rng.choice((8, 25, 60, 110)) * (0.6 if self.trained else 1) * rng.uniform(0.7, 1.6)
            parts = [rng.choice(("We look at the next case and add what is left", "Wait, the sum before was not quite right here", "This gives the same value as in the first line"))
                     + f" ({rng.randrange(1000)})" + rng.choice((".\n\n", ". But then ", ". ")) for _ in range(int(size))]
            out = ("" if text.endswith("<think>\n") else "<think>\n") + "".join(parts) + "done.\n</think>\n\n" + answer + "<|im_end|>"
        ids = self.tokenizer.encode(out, add_special_tokens=False)
        bias, reason = params.logit_bias or {}, None
        ids = [t for t, b in bias.items() if b > 0] or [t for t in ids if t not in bias]
        for k, t in enumerate(ids):
            if t in (params.stop_token_ids or ()):
                ids, reason = ids[:k + 1], t
                break
        room = min(params.max_tokens, self.longest - len(prompt))
        reply = SimpleNamespace(token_ids=ids[:room], text=self.tokenizer.decode(ids[:room], skip_special_tokens=True), finish_reason="stop" if len(ids) <= room else "length", stop_reason=reason if len(ids) <= room else None)
        if params.logprobs is not None:
            reply.logprobs = [{t: SimpleNamespace(logprob=-1.0)} for t in reply.token_ids]
        return SimpleNamespace(request_id=number, finished=True, outputs=[reply], prompt_token_ids=prompt, num_cached_tokens=0)


class LLM:
    def __init__(self, model, revision=None, tokenizer=None, tokenizer_revision=None, enable_prefix_caching=None, gpu_memory_utilization=None, seed=0,
                 max_model_len=None, max_num_seqs=None):
        self.llm_engine = Engine(model, tokenizer, max_model_len)
