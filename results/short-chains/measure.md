# How long Qwen3.5-4B thinks

360 new questions, limit 100,000 tokens. Length: mean thinking tokens of a question's replies.

| | <2k | 2-8k | 8-32k | 32-100k | right | not finished | median tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| math (200) | 0 | 18 | 123 | 59 | 86% | 5% | 22,165 |
| choice (100) | 11 | 79 | 10 | 0 | 64% | 0% | 4,810 |
| code (60) | 0 | 12 | 31 | 17 | 53% | 9% | 22,270 |

| Band | questions | solved at least once | right |
| --- | ---: | ---: | ---: |
| <2k | 11 | 11 | 98% |
| 2-8k | 109 | 104 | 74% |
| 8-32k | 164 | 151 | 82% |
| 32-100k | 76 | 56 | 56% |

Solved only after 8,192 tokens: 139 mathematics and choice questions. Longer than 8,192 tokens: 192.

**Sampling: plain.** Runs into the limit: 5% without the presence penalty, 1% with it.

**Training length: 16,384 tokens.** All replies inside: 8,192: 28% of the questions, 16,384: 44% of the questions.

| Generated | replies | M tokens | hours | tokens/s |
| --- | ---: | ---: | ---: | ---: |
| plain.jsonl | 1440 | 32.9 | 2.49 | 3,663 |
| penalty.jsonl | 720 | 12.9 | 0.82 | 4,361 |
