from enum import Enum


class RequestOutputKind(Enum):
    CUMULATIVE = 0
    FINAL_ONLY = 2


class SamplingParams:
    def __init__(self, temperature=1.0, top_p=1.0, top_k=0, min_p=0.0, max_tokens=16, seed=None, stop=None, stop_token_ids=None, presence_penalty=0.0, logprobs=None, logit_bias=None):
        self.temperature, self.top_p, self.top_k, self.min_p, self.max_tokens, self.seed, self.stop = temperature, top_p, top_k, min_p, max_tokens, seed, stop
        self.stop_token_ids, self.presence_penalty, self.logprobs, self.logit_bias = stop_token_ids, presence_penalty, logprobs, logit_bias
