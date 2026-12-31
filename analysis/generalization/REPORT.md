# Why learned stopping does not generalise, and what to train instead

**Research note | 22 December 2026, results added until 31 December | exploratory. Sections 1–4 use stored data only. Section 5 is the proposal as first written, with corrections marked. Section 7 holds the results of the runs on the RTX box; their full outputs (`runs/prompt_screen`, `runs/distill`) are too large for the repository. The plans written before each round and the verdicts are in `rounds/`.**

**Answer.** Our training taught the model *when to close*, as an absolute length. It left the reasoning itself unchanged. An absolute length cannot transfer to problems longer than the training problems. BottleCap's models show a different signature: a roughly proportional cut at every length. The proposal is to stop training on stop points and instead distil a brisker version of the same model, token by token, at every depth of a trace, and only where the shorter answer is still right. **Tested on Qwen3-4B, this works for length but not yet for accuracy on long problems.** The trained model uses 29% fewer tokens on 660 held-out questions of mixed length at the base's accuracy (−0.1 points [−1.9, +1.6]). On 390 new questions with at least 8k thinking tokens it uses 26% fewer and **loses 3.8 points [−6.5, −1.2]**, more than the 2 this project allows. A model trained only on replies below 8k tokens shortens longer problems just as well (slope 1.01), which is the transfer our stop-point training lacked. A third round of training, on long questions and aimed at the place where a reply goes wrong, did not repair the accuracy (30 December). Fine-tuning on the model's own shortest right replies shows no clear loss on 160 held-out questions, but saves almost nothing (31 December).

**Status of the claims.** Sections 1 and 2 are measured on our data. Section 3 separates what BottleCap says from what I infer. Section 5 is my own combination of published parts. Its main idea held up in tests: the cut is close to proportional at every length (slope 0.92). The final model met the rules written before rounds r12 and r13, narrowly on two of the three; a larger test then showed that one of them, no loss on long questions, had been met by luck. One central part, pinning the closing token to the base, was wrong and has been replaced (section 7). Training is only worth doing if it beats simply prompting the base model (section 6). It does so clearly only on tasks with explicit constraints; elsewhere it saves about 3 points more tokens at equal accuracy.

## 1. The failure, measured

### Same base model, same six benchmarks

| Benchmark | Our short 27B adapter, thinking tokens | Cut | Δ accuracy | ThinkingCap-Qwen3.8-27B, thinking tokens | Cut | Δ accuracy |
|---|---|---:|---:|---|---:|---:|
| MMLU-Pro | 5,210 → 343 | −93% | −4.6 pp | 3,725 → 1,591 | −57% | −0.9 pp |
| IFBench | 8,031 → 316 | −96% | −37.4 | 7,961 → 4,266 | −46% | −0.0 |
| AIME 2026 | 19,449 → 5,659 | −71% | −38.3 | 15,663 → 10,934 | −30% | −3.9 |
| HMMT November | 21,601 → 1,640 | −92% | −50.8 | 14,443 → 10,037 | −31% | −1.0 |
| LiveCodeBench | 28,155 → 1,401 | −95% | −38.7 | 28,395 → 22,645 | −20% | +0.1 |
| HMMT February | 34,936 → 1,772 | −95% | −51.5 | 23,211 → 18,099 | −22% | −1.1 |

The harnesses differ, so compare the pattern and not single rows. ThinkingCap cuts *less* where problems are longer. Our adapter lands between 300 and 5,700 tokens whatever the problem needs.

### Length slope on 4B

For each of the 200 development questions I took the geometric mean of thinking tokens over 4 draws and regressed log(adapter) on log(base). A slope of 1 means a proportional cut. A slope near 0 means an absolute length. Cells give the length ratio and the accuracy change in pp.

| Run | Slope | Base <0.5k (69 q) | 0.5–2k (44) | 2–8k (42) | ≥8k (45) |
|---|---:|---|---|---|---|
| Base, half vs half | 0.98 | | | | |
| 02 Controller | 1.00 | 0.99 / 0.0 | 1.00 / +2.8 | 1.01 / −1.8 | 0.99 / +1.7 |
| 03 Trace control | 1.02 | 0.65 / −0.7 | 0.32 / 0.0 | 0.41 / −4.8 | 0.80 / +8.3 |
| 04 Equal close weight | **0.29** | 0.72 / −2.2 | 0.30 / −2.3 | 0.10 / −22.0 | **0.03 / −25.6** |
| 05 Conservative labels | 1.03 | 0.64 / −1.1 | 0.34 / +2.3 | 0.43 / −3.6 | 0.83 / +1.1 |
| 06 Combined | **0.33** | 0.74 / −1.8 | 0.36 / −0.6 | 0.11 / −11.3 | **0.04 / −18.3** |
| 07 RL control, step 50 | 1.00 | 1.06 / −1.1 | 0.97 / +1.7 | 1.00 / +0.6 | 1.02 / +5.6 |
| 08 Efficiency RL, step 40 | 1.00 | 1.03 / −1.4 | 0.92 / +2.8 | 0.97 / +1.8 | 0.99 / +9.4 |

The runs fail in two opposite ways. Weighting long closes equally (04, 06) collapses long problems to 3–4% of their length. Not doing so (03, 05) cuts the middle hard and leaves long traces mostly alone. The slope near 1 for 03 and 05 hides that U-shape, so always read the slope together with the buckets. RL (07, 08) moved length nowhere, possibly because it trained too little (2.5).

## 2. Why it happens

**2.1 A learned close probability is a clock.** Stop-point training raises the chance of `</think>` at paragraph boundaries. If the model cannot tell how much work remains, that chance *h* is roughly constant and expected length is about 1/*h* paragraphs, whatever the problem needs. The earlier audit measured the consequence: at *h* = 0.15 only 3.9% of traces survive 20 boundaries, while fewer than 1% wrong exits over 50 boundaries needs *h* ≈ 0.0002 at each one. No single setting serves both a 300-token and a 30,000-token problem.

**2.2 The reasoning did not get more efficient.** At equal depth, the density of "wait", "but", "maybe" and similar words per 1,000 tokens is nearly the same in the base and in the stop-trained models (for "wait", 3.75 vs 3.62 at 1–4k and 2.83 vs 2.51 at 4–8k). Training changed where the trace ends and little else that this measure can see.

**2.3 Cutting the tail has a low ceiling.** On 4B only 14.3% of thinking tokens lie after the earliest sufficient cut (27B: 37.6%). A perfect stopper could not save more than that. The labels are also biased, because "earliest cut that happened to be correct" selects lucky cuts.

**2.4 What does separate long from short traces.** For two correct traces of the same question, essentially all the length difference is the *number* of paragraphs. Tokens per paragraph contribute about 0%. So the saving is in taking fewer steps, not in terser steps or an earlier exit. RECAP (2609.27156) reports the same for compressed models. The base already does this by chance: at ≥8k the shortest of its 4 draws, when correct, is 0.80× its mean correct length.

**2.5 Why efficiency RL did nothing.** In run 08 the length bonus had a standard deviation of 0.016 across a group. The correctness reward had 0.50–0.75. The length signal was **30–46 times weaker**, over only 50 steps.

*Correction, 30 December.* The training itself may also have been too weak. Runs 07 and 08 changed the weights by 0.36 and 0.35 (norm of the adapter's change), `gate2_close` by 5.96, about 17 times more. So these runs do not show that RL cannot shorten replies. They show that this small amount of it did not.

**2.6 Our earlier reward contained the same mistake.** `1 − α · length / domain mean` charges by an absolute scale, so a 30k-token maths problem pays far more than a 1k one from the same domain. Together with the 6,144-token rollout cap, the model never saw a long problem rewarded for staying long.

**2.7 Our screen is too noisy to judge the long bucket.** Two *identical* models on the 45 questions at ≥8k (4 draws) differ by a standard deviation of 3.9 pp. The −3 pp rule would fail a perfect model 22% of the time. The +8.3 and +9.4 pp in the table are about two standard deviations, so treat them as unproven.

**The arithmetic of the fix.** Suppose a trace is *N* necessary steps, each with *b* detours on average. Its length is N(1+b). Lowering the detour rate to *b′* gives the ratio (1+b′)/(1+b). *N* cancels, so the cut is the same for short and long problems. A *rate* transfers to unseen lengths. A *stopping length* does not.

## 3. How BottleCap did it

### What they state
All figures are their own reports.

- The [Qwen3.6 post](https://bottlecapai.com/post/thinkingcap-qwen3-6-27b/) says: "The training objective rewarded efficient reasoning rather than simply rewarding correctness", on "a curated set of problems covering multiple domains and difficulty levels", kept "as non-invasive as possible".
- The named in-domain sets are **short and easy**: GSM8K, ARC, CommonsenseQA, OpenBookQA, QASC, SciQ. The effect still carried to HMMT (39,277 → 27,388 tokens, −3.3 pp) and LiveCodeBench (−41%, +3.6 pp). **So short training data is not by itself what broke our model.**
- They first shortened the final answer by accident, and compare the method to a human "penalty" for long answers.
- The [Qwen3.8 post](https://bottlecapai.com/post/thinkingcap-qwen3-8-27b/) reports "much more focus this time on the harder benchmarks", trained at the `xhigh` effort setting. Lowering the base's own effort dial to medium saves 52% but costs 9.2 pp, against 37% and 0.9 pp for ThinkingCap.
- The [Nemotron post](https://bottlecapai.com/post/thinkingcap-nemotron-3-5-lightning/) says medians fall more than means, so "the compression is spread across questions rather than coming from a few runaway generations being cut".
- The [Gemma post](https://bottlecapai.com/post/thinkingcap-gemma-4-26b/) reports looping falling from 3.64% to 0.76%.

**They do not publish the algorithm, reward, optimizer or full dataset**, and I found no paper or interview that does.

### What the open weights show
I compared public checkpoints with their bases, a few tensors per model. The two 27B ThinkingCap repositories are gated and I left them alone.

| Model | Relative size of change | Structure |
|---|---|---|
| ThinkingCap-Gemma-4-26B, layer 12 | 0.0009–0.0015 on attention and dense MLP | Norms and router identical, and the two expert matrices sampled identical. One direction holds 25–56% of the change |
| ThinkingCap-Qwen4-35B, layer 12 | 0.0003–0.0017 on attention output and shared expert | Norms and expert gate identical |
| Swift-Qwen3.8-27B, layer 11 (competitor) | 0.0044–0.0050 | Spectrum breaks at exactly 32: a merged rank-32 LoRA |

ThinkingCap is a very light edit of ordinary linear layers, 3–15 times smaller than Swift's. The changes sit near the rounding level of the stored weights, so the rank cannot be recovered and the objective certainly cannot.

### What I infer
The most likely recipe is RL with a correctness reward and a length penalty, applied lightly to the thinking span through an adapter merged afterwards. That is inference from the wording and the weights, not a finding. What we can rely on is the **signature**: proportional cuts, medians falling more than means, few loops, small weight change.

## 4. Other clues

**Swift is the most useful one**, because its author described a recipe ([HN thread](https://news.ycombinator.com/item?id=49727511), [model card](https://huggingface.co/ukisai/Swift-Qwen3.8-27b)):
1. Collect long traces and find the tokens common to overthinking.
2. Penalise those tokens at inference. Plain cross-entropy training on the resulting traces "did not work at all".
3. Train a LoRA with a **loss on those tokens**. "The reasoning reduction seemed to be generalizing."
4. Repair accuracy with RL, on-policy distillation and parts of the ThinkingCap-3.6 adapter.

Swift 1.0 reports 46–58% lower median tokens at −4.7 to +4.8 pp. The AIME loss (98.7 → 94.0) is blamed on wrongly penalising a token that maths needs.

| Source | What it shows | What we take |
|---|---|---|
| [CRISP 2603.05433](https://arxiv.org/abs/2603.05433) | The same model with a "be concise" prompt teaches the model without it, by reverse KL on its own rollouts. Similar results with 1K, 4K, 8K and 30K rollouts. Qwen3-14B: MATH −35%, AIME24 −20%, no loss. Qwen3-8B loses 4.6 pp on AIME25 | The core method. A behaviour at each token does not need full-length training |
| [BIRD 2607.15736](https://arxiv.org/abs/2607.15736) | Works on **Qwen3-4B with LoRA**. Short warm start on whole concise traces, then distillation on 1,024-token windows. Doing SFT last hurts badly | Warm start and order. Evaluated at an 8,192 cap, so it says nothing beyond 8k |
| [2606.00206](https://arxiv.org/abs/2606.00206) (Meta) | Lowering the logits of about 50 hesitation words cuts 12–23% with accuracy kept on average. Penalising maths tokens lengthens traces and costs 9.5 pp | A second teacher, and a warning about the word list |
| [DDCA 2602.02099](https://arxiv.org/abs/2602.02099) | Length compared only among correct answers to the *same* question, scaled by solve rate | The reward for stage 2 |
| [Apriel 2604.02007](https://arxiv.org/abs/2604.02007), [ALP 2506.05256](https://arxiv.org/abs/2506.05256) | Penalty scaled by solve rate. Apriel gains 6.6 pp on AIME25 over a fixed penalty | Ease off on questions the model finds hard |
| [Prefix distillation 2602.15260](https://arxiv.org/abs/2602.15260) | Distilling on prefixes matches full rollouts at 2–47× less compute | Windows are affordable |
| [khudgins reproduction](https://github.com/khudgins/ornith-thinking-cap) | Unaffiliated GRPO guess at ThinkingCap with a fixed 2,048-token scale. GSM8K 533 → 136 tokens | Shares our blind spot. Its author is unsure about long reasoning |

**One popular idea is weaker on our model.** I compared 316 pairs of correct traces for the same question. Only "Wait" is denser in the longer trace (1.20×). "But" and "Alternatively" are flat (0.99× and 0.98×), and marker density early in a trace does not predict its final length (r = 0.03). This is correlational, but it puts the concise-prompt teacher first and the word penalty second.

## 5. Proposal: change the rate, not the clock

### Teacher
Let π₀ be the frozen base, *x* the question, *h* the trace so far and *c* a concise-reasoning instruction.

```
score(v) = log π₀(v | x, h) + a(x) · [ log π₀(v | c, x, h) − log π₀(v | x, h) ]
T(</think>)  = π₀(</think> | x, h)                      # closing stays the base's own
T(v)         = (1 − T(</think>)) · softmax over v ≠ </think> of score(v)
```

- **Closing is pinned.** *(Wrong as written; see "Why replies stay open" in section 7. The repaired target holds `</think>` at the prompted model's probability.)* The base decides to close from what is already on the page, so a brisker trace reaches that state sooner. The student is never taught a new stopping rule. This removes the failure in 2.1 by construction.
- **`a(x)` is a dial.** Use 1 by default and 0 where the student solves the question less often than the base. At 0 the teacher is the base, so hard questions pull the student back to normal behaviour.
- **Optional word penalty.** Subtract λ for selected words at paragraph starts only, beginning with "Wait".

Start from the CRISP v2 prompt, which asks for brevity on easy problems and says not to over-compress hard ones.

### Loss and data: windows at every depth (the new part)
1. Take a trace and cut it at a depth drawn equally from 0, 1k, 4k, 8k and 16k tokens.
2. Let the student continue for 512–1,024 tokens.
3. Minimise KL(student ‖ teacher) on that window only. Weight every depth bucket equally.
4. Refresh the traces with the current student about every 50 steps.

CRISP and BIRD train from the start of a trace. Sampling depth directly makes the model practise position 16,000 as often as position 0, without paying for full rollouts, and the 962 calibration questions already have stored base traces to start from. The student prompt never contains *c*.

### Settings to start with
LoRA rank 16, learning rate 1e-6 to 1e-5 (check on 10 steps), 32 windows per step, 100 steps, checkpoint every 25. Keep the earliest checkpoint that meets the length target, because CRISP loses accuracy when pushed further. An optional warm start is one epoch on whole, correct, naturally short traces of *all* lengths. Never train on truncated traces, and never run SFT after distillation.

### Stage 2, only if stage 1 is safe but too weak
RL with the length term made relative and strong enough to matter. For a group of *n* answers with *k* correct:

`advantage = (r − mean r) − β · (k/n) · z`, where *z* is the standardised log length among the *correct* answers of that question, and 0 for wrong answers.

With β = 0.2 the length signal is about 12 times stronger than in run 08. Keep a KL penalty to the base and a 32k cap. Halve β whenever accuracy on the guard set drops.

## 6. Test plan and stop rules

| Stage | What | Pass | Otherwise | Cost (estimate) |
|---|---|---|---|---|
| **0a** Length | Six prompts × 1 draw on 66 dev and old-validation questions, 40 of them ≥8k (`prompt_screen.py`). The base model and the earlier trained models come from stored replies to the same questions. No training. Word penalties were added in a second round | Ratio ≤0.85 at ≥8k and slope 0.9–1.1 | Drop that prompt | 2 H200 h or 5 RTX h |
| **0b** Accuracy | Best two or three prompts on the remaining ≥8k dev and old-validation questions (up to 77 more), compared with the stored base draws | At most −2 pp at ≥8k | **No teacher passes: stop. Distillation cannot help 4B** | 4 H200 h or 11 RTX h |
| **0c** Mechanism | Score stored base traces under the prompts and compare closing probability with other tokens, by depth (`distill.py score`) | Most of the shift is outside `</think>` | The prompt is also a clock, so pinning would remove its effect | <1 h |
| **1** Distil | 100 steps with pinned closing, and the same run without pinning | Ratio ≤0.85 at ≥8k, slope 0.9–1.1, accuracy within the screen, **and better than the best prompt (rule below)** | Not better than the prompt: ship the prompt. Compare the two runs to see whether pinning matters | 7 H200 h per run |
| **1b** Length transfer | Train only on questions with base thinking <8k, test above (design in `10-replication.md`) | Same slope and ratio as the full run | The method is still length-bound | 7 H200 h |
| **2** RL | 50 steps with the relative reward | Extra saving at equal accuracy | Keep stage 1 | 13 H200 h |
| **27B** | Repeat 0 and 1 | As above | | Budget separately |

### What happened to each stage

Everything ran on the RTX box and used none of the H200 hours.

| Stage | Outcome |
|---|---|
| 0a | Passed by four of six prompts; `v1_direct` chosen |
| 0b | Not settled by r4: every arm, the prompt included, was 3–6 points below the base, with intervals of about ±7. I continued, because that is too wide to tell a loss of 2 from one of 7. Read strictly, the rule said stop |
| 0c | Passed: none of the prompt's effect lies in the decision to stop |
| 1 | Token half passed, accuracy half failed. The run without pinning was not made as planned; pinning turned out to be wrong for another reason |
| 1b | Passed, on stored replies and by generation (r14): training below 8k carries over to longer problems |
| 1c | Added after r5, not in the original plan: brevity only where the student is right. Passes the rules of r12 and r13, two of them narrowly. Fails the larger test on long questions of 24 December |
| 1c, third round | Added on 29 December: long training questions, and correction only where the reasoning goes wrong. Both models still lose accuracy on the same long questions, so this line ends |
| Fine-tuning on the shortest right replies | Added on 30 December, a different method. Saves at most 4% where 10% was required, so it stopped before the long test |
| 2, 27B | Not started |

### Training must beat the prompt

The teacher is the base model with an instruction, so the obvious alternative is to send that instruction every time and train nothing. That is the baseline for every trained model here, on the same questions and draws.

**Rule.** At ≥8k a trained model must save at least 5 points more thinking than the best prompt from stage 0, with the 95% interval of the paired difference above zero, and be no less accurate than that prompt beyond the −2 pp gate. Otherwise use the prompt. The 5 points are my choice, not a published threshold.

Published comparisons suggest training adds something, but not everywhere:

| Model, source | Benchmark | Prompt only: saved / Δ accuracy | Trained: saved / Δ accuracy |
|---|---|---:|---:|
| Qwen3-4B, BIRD Table 1 | MATH-500 | 33% / +3.8 pp | 63% / +3.8 pp |
| | AIME 2024 | 14% / +3.3 | 29% / +10.0 |
| | AIME 2025 | 12% / +4.6 | 23% / +11.2 |
| Qwen3-8B, CRISP Table 5, prompt v2 | MATH-500 | 21.5% / −1.5 | 31.6% / 0.0 |
| | AIME 2024 | 9.8% / −1.6 | 17.1% / −1.2 |
| | AIME 2025 | 5.3% / −6.7 | 17.5% / −4.6 |
| | GPQA (not trained on) | 30.7% / −2.0 | 17.2% / −3.2 |
| Qwen3-14B, CRISP Table 5, prompt v2 | AIME 2024 | 13.0% / −1.7 | 19.7% / 0.0 |
| | AIME 2025 | 10.1% / +2.5 | 16.8% / −2.1 |
| | GPQA (not trained on) | 26.0% / −1.7 | 20.7% / −0.2 |

- On hard maths training saves about 7–15 points more than the prompt. On GPQA, which it was not trained on, the prompt saves more.
- The prompt saves least on long problems, which are the ones we care about. Stage 0a measures that directly.
- BIRD's numbers use an 8,192 cap and leave truncated answers out of the length, so they say little about ≥8k.
- [Kamzik-1](https://huggingface.co/mrtineu/kamzik-1) does not settle it. Its hints came from an already correct trace, and the only prompt-only run I found there has 6 questions.

### Notes

- **Noise.** With 200 dev questions × 4 draws, two identical models differ by about 3.9 pp at ≥8k (standard deviation), and stage 0a has one draw per prompt. The −2 pp gate is still a rough one, so report intervals. The calibration set is a training pool, so a fresh long set is needed for the final claim.
- **Always report** the slope, ratio and accuracy per bucket, closing probability on fixed base traces, looping, truncation, and answer length. The last one catches reasoning that moves into the answer, as in our 27B decision model.
- **Budget.** Runs 07 and 08 took 21.5 of the 50 H200 hours set aside for 4B, so at most 28.5 remain. That covers stage 1 with its ablation and evaluations if stage 0 runs on the RTX box. Stage 1b fits narrowly. Stage 2 needs a new allocation.
- **Cost basis.** Generation at 9.4M tokens/h (H200) and 3.4M/h (RTX), and 105k training tokens per minute, all measured in earlier runs. Stage 1 assumes about 4 minutes per step including both teacher passes.

## 7. Results so far

### Stages 0a and 0c: a prompt gives a proportional cut, and not by stopping (round r1, 23 December)

66 questions, one draw per prompt, against stored base draws 1–3. 40 of the questions have ≥8k base thinking tokens (20 maths, 20 code). Programs are judged.

| Prompt | Slope | Thinking at ≥8k [95%] | 8–16k (26 q) | ≥16k (14 q) | Tokens saved at ≥8k | Δ accuracy at ≥8k, points [95%] |
|---|---:|---|---:|---:|---:|---|
| v1_direct | 1.00 | 0.74 [0.64, 0.85] | 0.66 | 0.91 | 20% | −2.5 [−13, +8] |
| v3_needed | 0.89 | 0.71 [0.62, 0.80] | 0.65 | 0.82 | 24% | +2.5 [−5, +10] |
| half | 0.96 | 0.74 [0.64, 0.83] | 0.69 | 0.83 | 20% | +2.5 [−6, +11] |
| v4_expert | 0.96 | 0.79 [0.70, 0.89] | 0.74 | 0.89 | 17% | −2.5 [−10, +5] |
| v2_careful | 0.98 | 0.84 [0.74, 0.95] | 0.78 | 0.96 | 11% | 0.0 [−9, +9] |
| no_recheck | 0.98 | 0.87 [0.80, 0.95] | 0.89 | 0.85 | 9% | 0.0 [−8, +8] |

- **0a passes** for v1_direct, half, v4_expert and v2_careful. v3_needed misses the slope limit by 0.01. The first three prompts cannot be told apart on 40 questions.
- **Maths shortens more than code**: v1_direct gives 0.64 on maths and 0.86 on code.
- **The cut is weakest at ≥16k**, on few questions.
- **Accuracy is not settled.** The intervals are about ±10 points wide, so none of this passes or fails the −2 pp gate of 0b.

**0c passes completely.** On 64 held-out stored base replies, 0.0% of the prompts' effect lies in the decision to write `</think>`, and the stop ratio is 1.00 at every reply length. The prompts change what is written and leave the stopping behaviour alone, which is the opposite of our stop-point training. The effect per token fades with depth: for v1_direct 0.026 nats at 0–1k, 0.0087 at 1–4k, 0.0066 at 4–8k, 0.0049 at 8–16k and 0.0031 above 16k. This fits the weak cut at ≥16k and is the opening for training: it can restore or amplify an instruction that the model gradually stops following.

### Word penalties: another proportional cut without training (round r2, 23 December)

Same 66 questions. In long replies the model opens many paragraphs with a word that re-checks or starts over, and the share grows with length: paragraphs opening with "But" are 8.6% of all in replies below 2k tokens and 20.3% above 16k. The penalty subtracts a constant from the logits of seven such words (Wait, But, Alternatively, Hmm, However, Maybe, Another), only in the form that stands at the start of a paragraph. It acts at every step, so it is a rate by construction. "Ban" is NoWait (2506.08343).

| Penalty | Slope | Thinking at ≥8k [95%] | Maths | Code | Tokens saved at ≥8k | Δ accuracy at ≥8k, points [95%] |
|---|---:|---|---:|---:|---:|---|
| 1 | 1.04 | 1.05 [0.96, 1.15] | 1.07 | 1.02 | −6% | −12.5 [−23, −4] |
| 2 | 0.96 | 0.82 [0.73, 0.92] | 0.84 | 0.80 | 16% | 0.0 [−12, +12] |
| ban | 0.99 | 0.81 [0.72, 0.90] | 0.77 | 0.85 | 14% | −2.5 [−12, +7] |

- Penalties 2 and "ban" pass the 0a rule. Neither beats `v1_direct` on the same questions.
- Penalty 1 saves nothing. Its accuracy interval excludes zero, but the stronger penalties show no such loss and nine arms were tested, so it may be chance.
- On code, where prompts save least, penalty 2 saves as much as the best prompt (0.80, against 0.80–0.96 for the six prompts). Prompt and penalty act differently, so the next round tests them together.

### Stage 1: the distilled model keeps the cut at every length, but may lose accuracy (round r3, 23 December)

Training run `v1_a2`: teacher = base with `v1_direct`, amplified with a = 2, closing token pinned, 50 steps of 8 stored base replies (4.05M tokens, 85 minutes on the RTX). No reply was ever shortened or labelled with a stopping point. The student learned 77–89% of the teacher's shift, at every depth (77% above 16k). Three strengths of the same adapter were run (its LoRA weight times 1, 1.5 and 2.25), without any prompt, next to the best no-training combination. Same 66 questions as r1 and r2.

| Arm | Slope [95%] | Thinking at ≥8k [95%] | 8–16k (26 q) | ≥16k (14 q) | Tokens saved at ≥8k | Δ accuracy at ≥8k, points [95%] | Δ accuracy <8k (26 q) |
|---|---|---|---:|---:|---:|---|---:|
| distilled ×1 | 0.98 [0.88, 1.11] | 0.52 [0.43, 0.62] | 0.42 | 0.75 | 36% | −10.0 [−18, −3] | −11.5 |
| distilled ×1.5 | 0.92 [0.82, 1.05] | 0.35 [0.27, 0.43] | 0.27 | 0.55 | 52% | −7.5 [−19, +2] | −15.4 |
| distilled ×2.25 | 0.88 [0.76, 1.04] | 0.26 [0.20, 0.33] | 0.22 | 0.35 | 61% | −15.0 [−29, −2] | −15.4 |
| `v1_direct` + penalty 2, no training | 0.98 [0.91, 1.08] | 0.61 [0.53, 0.70] | 0.52 | 0.81 | 31% | −2.5 [−11, +6] | −15.4 |

- **The length problem is gone.** Our stop-point adapters with large cuts had slopes of 0.29 and 0.33 and left 4% of the thinking at ≥8k. Here a cut to 52% has a slope of 0.98. The cut still fades above 16k, less so at higher strength.
- **The token half of the rule passes.** Against `v1_direct` on the same questions the student saves 16 [9, 24], 32 [25, 40] and 41 [33, 50] points more at ≥8k.
- **The accuracy half does not.** ×1 loses 10 points at ≥8k and the interval excludes zero. The order of the three strengths (−10, −7.5, −15) shows how noisy 40 questions are. Most lost questions are ones the base itself solves only sometimes. The answers are wrong, not badly formatted.
- **Prompt plus penalty also beats the prompt alone** by 11 [3, 21] points of tokens, with no training. Its loss below 8k is 4 of 26 questions, one draw each.
- **It really did not learn to stop.** On 64 held-out base replies the student's shift is 0.0% stopping decision, and its stop ratio is 1.00 at every reply length, at ×1 and at ×2.25. The shift from base is about 3 times the prompt's in KL at every depth (0.080 against 0.026 nats at 0–1k, 0.0100 against 0.0031 above 16k), so in size ×1 is roughly an instruction 1.8 times as strong. A rough split of that shift gives about 1.6 in the teacher's direction and 0.8 that is not the teacher's. That second part is training error and is one possible cause of the accuracy loss.
- 13 arms have now been tried on these 66 questions, so the next round uses new ones.

### Stage 1 on 127 new long questions: more tokens saved than by the prompt, but maths suffers (round r4, 23 December)

127 questions with ≥8k base thinking tokens that no earlier round had used (89 code, 38 maths), five arms, one draw each. The criteria were written down before the run (`rounds/r4/PLAN.md`): token rule as in section 6, accuracy at most 2 points below the base.

| Arm | Thinking at ≥8k [95%] | Tokens saved | Δ accuracy, points [95%] | Maths: thinking, points | Code: thinking, points | Extra saving over `v1_direct`, points [95%] |
|---|---|---:|---|---:|---:|---|
| v1_direct | 0.80 [0.75, 0.84] | 19% | −5.2 [−12, +2] | 0.71, −6 | 0.84, −5 | |
| v1_direct + penalty 2 | 0.74 [0.69, 0.79] | 22% | −2.9 [−10, +4] | 0.63, −6 | 0.79, −2 | +3 [−2, +7] |
| distilled ×0.625 | 0.69 [0.64, 0.74] | 24% | −6.0 [−13, +1] | 0.51, −9 | 0.78, −5 | +5 [+1, +9] |
| distilled ×1 | 0.59 [0.54, 0.64] | 33% | −6.0 [−13, +1] | 0.38, −19 | 0.71, 0 | +14 [+10, +18] |
| distilled ×1.5 | 0.45 [0.40, 0.50] | 45% | −14.7 [−22, −7] | 0.25, −22 | 0.58, −12 | +26 [+21, +30] |

All 167 long questions of r1–r4 together:

| Arm | Tokens saved at ≥8k | Δ accuracy, points [95%] | Maths: saved, points | Code: saved, points |
|---|---:|---|---:|---:|
| v1_direct | 19% | −4.6 [−10, +1] | 28%, −4 | 16%, −5 |
| v1_direct + penalty 2 | 24% | −2.8 [−8, +2] | 37%, −4 | 19%, −2 |
| distilled ×1 | 35% | −7.0 [−13, −2] | 58%, −14 | 27%, −3 |
| distilled ×1.5 | 49% | −13.0 | 72%, −16 | 40%, −11 |

- **No arm meets the accuracy criterion**, the prompt included. ×1 and ×0.625 meet the token rule and are level with `v1_direct` in accuracy (−0.8 [−9, +7]).
- **The loss of ×1 is mostly in maths**, where the same training cuts far deeper (0.38) than in code (0.71). One strength does not suit both.
- **The lost maths questions are real reasoning errors.** In three wrong replies read in full, the model accepts a wrong step and its check repeats the same mistake.
- These intervals are too wide to separate a loss of 2 points from one of 7. Fifty of the 127 questions have a single reference draw.

### Stage 1b: training only on short replies carries over to long ones (23 December)

`v1_a2_short` is the same training on replies with less than 8k thinking tokens. It took 12 minutes instead of 85. On held-out replies its shift is as large as that of `v1_a2` far beyond the lengths it was trained on: 0.0209 nats at 8–16k and 0.0149 above 16k, against 0.0174 and 0.0100. Its stop ratio is 1.00 at every length and 0.0% of the shift is the decision to stop. This is a measurement on stored replies; round r14 tests it by generation.

### Where the student goes wrong: 535 training questions (round r5, 23 December)

`v1_a2/step50` answered every training question that the base had solved in both stored draws. From four-draw data elsewhere, the base would solve about 95.6% of such questions again (constraint 91%, code 89%, choice 97%, maths 98%, tool 99%).

| Task type | Questions | Student right | Base, expected | Thinking tokens saved |
|---|---:|---:|---:|---:|
| Maths | 178 | 92% | 98% | 64% |
| Code | 83 | 78% | 89% | 23% |
| Choice | 140 | 90% | 97% | 45% |
| Constraint | 59 | 54% | 91% | 41% |
| Tool | 75 | 99% | 99% | 0% |
| All | 535 | 86% | 96% | 47% |

- **Short tasks lose too, and constraint loses most.** The replies I read drop an explicit instruction, such as "no digits" or "end with a question". A brisk style skips the final check against the instructions. The long-question rounds could not show this, because they hold only maths and code.
- So the student is not simply shorter. On about 10% of questions it is shorter where it should not have been.

### Stage 1c: reward brevity only where the student was right (23 December)

The replies of r5 are used as training data, starting from `v1_a2/step50`. On a reply that was right, the teacher is the amplified prompt as before. On a reply that was wrong, the teacher is the base itself, which pulls the student back on that kind of problem. A quarter of each batch are wrong replies. No reply is shortened and closing stays pinned. Two versions, 50 steps of 8 replies and about 19 minutes each:

| Model | a on right replies | Distance from base on wrong replies, first → last 10 steps (KL) |
|---|---|---:|
| `gate_code2` | 2 for code, 1 for everything else | 0.030 → 0.013 |
| `gate_a2` | 2 everywhere | 0.041 → 0.035 |

The gentler version learned the gate; the stronger one hardly did. Round r6 tests both on 439 held-out questions.

### The gate repairs most of the accuracy loss, and gives back tokens (round r6, 23 December)

439 held-out questions that every stored base draw solves, one draw each. The base is drawn again as the control and gets 97.7%. Rules written down before the run (`rounds/r6/PLAN.md`): at most 2 points below that control, no task type more than 5 below, and more tokens saved at ≥8k than `v1_direct` + penalty 2. A reply that never closes its thinking counts as wrong. The grader first accepted some of these, so the table corrects earlier figures of −2.7 for `gate_code2` and −4.3 for `gate_a2`.

| Arm | Δ accuracy, points [95%] | Maths | Code | Choice | Constraint | Tool | Tokens saved, all | Tokens saved at ≥8k (61 q) [95%] |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `v1_a2` (no gate) | −7.7 [−10.7, −5.0] | −5.7 | −2.0 | −4.3 | −27.4 | −2.0 | 49% | 43% [35, 51] |
| `gate_code2` | −3.4 [−5.7, −1.1] | −4.1 | 0.0 | −7.5 | −1.4 | −2.0 | 33% | 34% [28, 39] |
| `gate_a2` | −8.9 [−12.3, −5.7] | −19.7 | −4.1 | −3.2 | −8.2 | −3.9 | 31% | 28% [11, 43] |
| `v1_direct` + penalty 2, no training | −3.9 [−6.2, −1.6] | 0.0 | 0.0 | −3.2 | −16.4 | −2.0 | 40% | 35% [27, 43] |

- **Neither gated model passes.** `gate_code2` misses by 1.4 points overall and by 2.5 on choice, and it saves no more than the prompt with the penalty.
- **The gate does what it was built for.** The loss falls from 7.7 to 3.4 points, and from 27 to 1 on constraint tasks. Part of this is simply a milder cut: maths went from 60% to 34% saved.
- `gate_a2` leaves 22 maths replies open: 9 loop until the limit and 13 end without closing the thinking. Dropped.
- **Trained model and prompt fail on different questions.** The prompt with penalty is as good as the base on maths and code and poor on constraint. The gated model is good on code and constraint and poor on choice, where most of its misses are medical questions it wavers on. Round r7 combines the two.

### Gated model plus word penalty: passes only if open replies count as right (round r7, 23 December)

`gate_code2` with penalty 2 on the same 439 questions, and both `gate_code2` versions on the 167 long questions. Rules in `rounds/r7/PLAN.md`.

| 439 questions | Δ accuracy, points [95%] | Maths | Code | Choice | Constraint | Tool | Tokens saved, all | Tokens saved at ≥8k [95%] |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `gate_code2` + penalty 2 | −3.2 [−5.7, −0.9] | −7.4 | 0.0 | −3.2 | 0.0 | −2.0 | 34% | 36% [29, 43] |

| 167 long questions | Extra saving over `v1_direct` | Δ accuracy to `v1_direct` | Extra saving over `v1_direct` + penalty 2 | Δ accuracy to it |
|---|---|---:|---|---:|
| `gate_code2` | +5.7 [+2.2, +9.5] | +1.8 | +0.9 [−2.7, +4.6] | 0.0 |
| `gate_code2` + penalty 2 | +7.9 [+3.9, +12.1] | 0.0 | +3.1 [−1.2, +7.4] | −1.8 |

- **Not promising.** With the grader as it was, the combination lost 1.8 points and passed the written rules. That was a loophole: 8 maths replies never close their thinking. Counted as wrong, the loss is 3.2 points and the rule fails.
- **Both beat the bare prompt on long questions**, in tokens and without losing accuracy to it. Neither clearly beats the prompt with the penalty, which needs no training.

### Why replies stay open: a missed token, and a training target that was wrong (23 December)

The base never does this: of 3,924 stored replies, none ends without closing and 12 run into the length limit. I compared the models at the point where the thinking was finished (`open_thinking.py`, `pin_target.py`) and found two causes.

1. **The student misses the token.** In all open replies of `gate_code2` and 2 of 6 of `gate_a2`, the base gives `</think>` a probability of 0.995–1.000 and the student 0.33–0.67. When it is missed, the student writes a stray token, puts the answer inside the thinking, and stops or loops there. This is one token among thousands in an average, so the loss hardly saw the error. The section 7 checks missed it too: they compared the average shift per token.
2. **The target itself was wrong.** This holds for the other 4 of 6. After a sentence such as "the answer is 12", the prompted model closes with probability 1.000, while the base goes on with "Wait" or "But" (98%). The target pinned `</think>` to the base's 1–7% and filled the rest with the prompted model's other options. Those are all junk, and amplification sharpened them: up to 0.91 on a stray line break and 0.84 on the end-of-reply token. **The student was taught to write a stray token there.** Base replies hardly contain such places, so the first training did not suffer from it. The student's own replies do.

So pinning closing to the base, a central part of my proposal in section 5, is wrong where the two models disagree about being finished. The repair has three parts:

- `--close prompt` holds `</think>` at the probability the *prompted* model gives it. That model shortens in proportion (slope 1.00 in round r1), so its closing is not a clock.
- `--cap 2` limits amplification: no token rises more than a factor of 7.4 above the prompted model.
- `--stop-weight` adds a term that looks only at the decision "close or go on" and sums it over the reply instead of averaging. The sum is the KL divergence between the two distributions of stopping time.

On four such places the target's mass on tokens the base finds very unlikely falls from 0.97 to 0.00. `gate_stop` was trained before I found the second cause and is dropped; round r9, which was to test it, was never run.

### The same check on training questions after the gate (round r8, 23 December)

`gate_code2` answered the 535 training questions of r5 again: 91.8% right (86.2% before the gate, 95.6% expected of the base) with 30% of the tokens saved (47% before). These replies are part of the training data of `gate2_close`.

### The repaired target: no open replies, and accuracy level with the base on easy questions (round r10, 23 December)

Two models, 50 steps each with the repaired target. Right replies pull towards the prompted model (a = 2 for maths, code and choice, 1 for constraint and tool), wrong ones towards the base.

- `gate_close` starts from `v1_a2/step50` and uses its replies (r5).
- `gate2_close` starts from `gate_code2/step50` and uses its replies (r8) together with those of r5, so it is a second round of the gate.

Same 439 questions and rules as r6 (`rounds/r10/PLAN.md`):

| Arm | Δ accuracy, points [95%] | Maths | Code | Choice | Constraint | Tool | Tokens saved, all | Tokens saved at ≥8k (61 q) [95%] | Open replies |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| `gate2_close` | **−0.5 [−2.5, +1.6]** | 0.0 | +2.0 | −1.1 | 0.0 | −2.0 | 40% | 35% [27, 43] | 0 |
| `gate_close` | −1.8 [−3.9, +0.2] | 0.0 | 0.0 | −3.2 | −2.7 | −2.9 | 38% | 35% [28, 41] | 0 |

- **Both pass**, the first arms to do so. Open replies fall from 22 (`gate_a2`) and 3 (`gate_code2`) to 0.
- At ≥8k they save as much as `v1_direct` + penalty 2, not more. Their advantage here is accuracy.
- The slope is 0.84–0.85, below the 0.9 of stage 0a: the cut is somewhat deeper on long problems than on short ones.
- These questions were used to choose between several models, and the base solves all of them, so this is not yet evidence about hard questions.

### The same two models on the 167 long questions (round r11, 23 December)

| Arm | Extra saving over `v1_direct` | Δ accuracy to `v1_direct` | Extra saving over `v1_direct` + penalty 2 | Δ accuracy to it | Δ accuracy to the base: maths, code |
|---|---|---:|---|---:|---|
| `gate2_close` | +5.1 [+1.6, +8.7] | −1.2 | +0.3 [−3.5, +4.0] | −3.0 | −5.7, −5.8 |
| `gate_close` | +0.4 [−3.4, +4.3] | +1.8 | −4.4 [−8.3, −0.4] | 0.0 | +1.1, −4.9 |

- `gate2_close`, named as the main model beforehand, **passes the written rule, but only just**: the margin over the prompt with the penalty is 0.3 points, which is noise. On long questions it is no better than that prompt.
- Every shortened arm, prompts included, is 3–6 points below the base here, one draw each.

### All 660 held-out questions against both forms of the prompt (round r12, 23 December, first of two draws)

`gate2_close`, `v1_direct` and `v1_direct` + penalty 2 on every held-out question (val 300, dev 200, selection 160), one fresh draw each. The base value of a question is the mean of its 2 to 4 stored draws; the base is right on 76.0%. Tokens are all tokens, thinking and answer. The rules in `rounds/r12/PLAN.md` were written before any reply and judge the claim on r12 and r13 together.

| Against the base | Slope | Accuracy, all 660, points [95%] | Tokens saved | Accuracy at ≥8k (167 q) | Tokens saved |
|---|---:|---|---|---|---|
| v1_direct | 0.93 | −2.9 [−5.5, −0.4] | 25% [22, 29] | −0.4 [−6.7, +6.1] | 22% [18, 26] |
| v1_direct + penalty 2 | 0.91 | −4.7 [−7.0, −2.5] | 31% [28, 33] | −7.6 [−13.1, −2.1] | 28% [24, 31] |
| `gate2_close` | 0.92 | **+1.5 [−0.6, +3.6]** | **29% [25, 32]** | +3.2 [−3.0, +9.5] | 24% [20, 28] |

| By task type: points, tokens saved | Maths | Code | Choice | Constraint | Tool |
|---|---:|---:|---:|---:|---:|
| v1_direct | −1.1, 42% | −0.7, 16% | −0.5, 32% | −12.2, 13% | −1.1, 10% |
| v1_direct + penalty 2 | −4.6, 45% | −6.5, 23% | −3.3, 34% | −7.2, 15% | −1.9, 6% |
| `gate2_close` | −1.1, 45% | +5.8, 19% | +0.2, 39% | +1.0, 30% | +1.5, −5% |

- **Against the stronger prompt (`v1_direct`) the trained model is 4.4 [+1.7, +7.1] points more accurate** and saves 3.3 [−0.2, +6.8] points more tokens.
- **The prompt itself causes the loss on constraint tasks**, not the penalty. It also shortens the answers (71 tokens against 122 for the base). The trained model keeps them (110).
- **No reasoning moved into the answer.** Mean answer length is 347 tokens for `gate2_close` and 366 for the base. All replies close their thinking and finish.
- **Nothing is saved on tool tasks.** The base uses about 200 tokens there. The −5% comes from three long replies.
- On the long questions the first draw (r11) had been about 6 points below the base and this one is 3 above it. One draw on 167 questions moves that much by chance.

### The claim, judged on both draws: passes the written rules, with little to spare (rounds r12 and r13, 23 December)

r13 is a second draw of `gate2_close` and `v1_direct` on the same 660 questions, rules unchanged. Together that is 1,320 replies per arm.

| Rule, written before r12 | Result on r12 + r13 [95%] | |
|---|---|---|
| (a) All 660, against the base: at most 2 points lost, at least 20% of tokens saved | −0.1 [−1.9, +1.6] points, 29% [27, 32] saved | holds |
| (b) 167 long questions, against the base: at most 2 points lost | −1.0 [−6.2, +4.3] points, 25% [22, 29] saved | holds here; **overturned** by the 390 new questions below |
| (c) Against the stronger prompt, `v1_direct`: more accurate over all 660 with the interval above zero, and at most 3 points fewer tokens saved | +2.6 [+0.7, +4.5] points, 3.7 [1.4, 5.9] points more saved | holds |

| By task type: points, tokens saved | Maths | Code | Choice | Constraint | Tool |
|---|---:|---:|---:|---:|---:|
| `gate2_close` | −2.1, 44% | +1.4, 21% | −1.6, 35% | +2.3, 27% | −0.2, 2% |
| `v1_direct` | −2.5, 40% | −0.4, 17% | −1.2, 32% | −8.9, 11% | −1.1, 8% |

The slope is 0.92, against 0.29 and 0.33 for our stop-point adapters with large cuts.

**What this does and does not show:**

- **The shortening without an overall loss is the solid part.** Over all 660 questions the second draw alone gives −1.7 [−3.9, +0.5] points and 30% saved, and all stored draws of all rounds give −0.4 [−2.0, +1.1] and 29%.
- **"No loss on long problems" is not shown.** The three draws of `gate2_close` on the 167 long questions gave −5.8, +3.2 and −5.2 points. All three together give −2.6 [−7.2, +1.8], which would miss the limit of 2. The written rule leaves the first draw out because the model was chosen on it. The plain prompt is in the same place (−2.8 [−7.4, +1.8]). The larger test at the end of this section settles it: the loss is real.
- **The accuracy advantage over the prompt comes from one task type.** On constraint tasks it is 11.2 [4.2, 18.3] points. On the other 539 questions it is +0.6 [−1.1, +2.4] points, with 3.4 [1.1, 5.6] points more tokens saved.
- **r13 alone would have failed (b) and (c)**: −5.2 points on the long questions, and +0.8 [−2.0, +3.5] against the prompt.
- **The section 6 rule**, at least 5 points more saved than the prompt at ≥8k, is not met: 3.3 [0.5, 6.0]. The r12 plan replaced it with (c), before the r12 replies but after r11 had shown a thin margin.
- One model (Qwen3-4B), one training run and one training seed. The sealed confirmation questions are unopened.

The checks beyond the written rules are in `rounds/r13/robustness.txt` and `verdict_r13_alone.txt`. They were made after seeing the result.

### Length transfer by generation: training below 8k shortens long problems just as well (round r14, 23 December)

`v1_a2_short`, trained only on replies with less than 8k thinking tokens, on the 193 questions of r3 and r4, against the stored replies of `v1_a2`, trained on all lengths. One draw each. Rule in `rounds/r14/PLAN.md`: ratio at most 0.85 at ≥8k, slope 0.9–1.1, and at most 10 points fewer tokens saved than `v1_a2`.

| Trained on | Slope [95%] | Thinking, 8–16k (95 q) | ≥16k (72 q) | All ≥8k (167 q) [95%] | Tokens saved at ≥8k | Δ accuracy at ≥8k, points [95%] |
|---|---|---:|---:|---|---:|---|
| Replies below 8k only | 1.01 [0.92, 1.14] | 0.46 | 0.60 | 0.52 [0.48, 0.56] | 40% | −7.0 [−13, −1] |
| All lengths | 1.03 [0.95, 1.16] | 0.51 | 0.67 | 0.57 [0.53, 0.62] | 34% | −7.0 [−12, −1] |

- **It passes.** The model shortens problems two or more times longer than anything it was trained on, in proportion, and by 6.4 [3.2, 9.6] points more than the model trained on all lengths. This is the direct opposite of the stop-point training.
- **Long training replies are not needed for length.** Training took 12 minutes instead of 85.
- **Length transfer is not accuracy transfer.** Both models lose 7 points at ≥8k. Neither has the correctness gate; whether the gate also carries over from short to long replies has not been tested.

### 390 new long questions: the model loses accuracy there (rounds long1 and long2, 24 December)

The 167 long questions were too few to tell a loss of 0 from one of 7. This test uses maths and code questions on which `gate2_close` was neither trained nor chosen: 480 that no experiment had used and the 240 of two sets from the earlier stop-point experiments. A question counts as long if one base draw has at least 8k thinking tokens, and that draw is not used again. This leaves 390 questions with three draws of the base and three of `gate2_close`. The rule was written before any reply (`rounds/long1/PLAN.md`): a loss if the whole interval is below zero, and no draws added afterwards.

**Verdict: it loses accuracy.**

| Questions | n | Right, base → model | Points [95%] | Tokens saved [95%] |
|---|---:|---:|---|---|
| **All new long questions** | 390 | 59.9% → 56.1% | **−3.8 [−6.5, −1.2]** | 26% [24, 28] |
| Maths | 183 | 79.6% → 76.1% | −3.5 [−6.9, +0.2] | 40% [37, 43] |
| Code | 207 | 42.5% → 38.3% | −4.2 [−8.1, −0.3] | 17% [15, 19] |
| Choosing draw 8–16k | 239 | 74.2% → 70.7% | −3.5 [−6.8, −0.1] | 31% [28, 34] |
| Choosing draw ≥16k | 151 | 37.3% → 32.9% | −4.4 [−8.8, −0.2] | 21% [18, 24] |
| Together with the earlier 167 | 557 | 57.7% → 54.2% | −3.5 [−5.7, −1.1] | 26% [24, 27] |

- **The loss is real; its size is less certain.** The estimate is above the limit of 2 points, but the interval still allows a loss as small as 1.2.
- **It is not a grading artefact.** Accepting answers inside unfinished thinking on both sides, or using only base draws made in this test, gives the same −3.8. Fewer than 1% of the replies lack the required answer form.
- **It does not come from one group.** Maths and code, and both length groups, lose about the same. The parts in `rounds/long2/result.txt` are too small to read one by one.
- **What is lost is reliability on problems the base can solve.** Where the first base draw is right (236 questions), the other base draws are right 86% of the time and the model 81%. Where it is wrong (154), both are at 18%.
- **The overall result stands, for its mix.** The 660 questions include 167 long ones. The more long problems a workload has, the less "no loss" applies to it.

**Likely cause, not tested.** The gate learns only from training questions that the base had solved in both stored draws, and few of those are long: 42 of the 535 replies in its first round had 8k thinking tokens or more, and 58 in the second, of which 17 and 15 were wrong. On the new questions the base itself is right only 60% of the time. So the gate has hardly seen the kind of problem on which the loss appears. The prompt it learns from is no safer there: −2.8 [−7.4, +1.8] on the earlier 167. It was not run on the new questions.

### Correcting only where the reasoning goes wrong: not shown to help (round local1, 29 and 30 December)

The gate pulls a wrong reply towards the base over its whole length, although most of it may be fine, and it had hardly seen long questions. This round trains on 166 long training questions and tests whether the correction works better at the place where the reply goes wrong. That place is found by letting the base finish the reply from several cuts: where it still gets to the right answer, the mistake comes later. Both new models start from `gate2_close` and train for 50 steps on the same replies. `local3` corrects only the eighth of the thinking that holds the mistake, `whole3` all of it. Plan and rules were written before any reply (`rounds/local1/PLAN.md`). One change was made during the run, before any training: more replies if too few mistakes were located, which happened (53 of the 60 needed; 112 with the second set).

**Verdict: both still lose accuracy, and aiming is not shown to help.** Same 390 long questions, three draws each:

| Model | Right | Points against the base [95%] | Tokens saved [95%] | Maths: points, saved | Code: points, saved |
|---|---:|---|---|---|---|
| `gate2_close` (before) | 56.1% | −3.8 [−6.4, −1.3] | 26% [24, 28] | −3.5, 40% | −4.2, 17% |
| `local3` | 57.4% | **−2.6 [−5.0, −0.1]** | 28% [26, 30] | −5.3 [−8.9, −1.8], 43% | −0.2 [−3.7, +3.4], 19% |
| `whole3` | 56.8% | **−3.1 [−5.7, −0.5]** | 24% [22, 26] | −5.5 [−9.5, −1.6], 38% | −1.0 [−4.3, +2.4], 16% |

- **Rule 1, no loss against the base: failed by both**, by `local3` narrowly.
- **Rule 2, aiming helps: not shown.** `local3` against `whole3` is +0.5 points [−1.9, +2.8], with 5.5% [3.5, 7.5] fewer tokens. The control with a random place was therefore not trained.
- **Rule 3, better than `gate2_close`: neither.** `local3` +1.3 [−1.2, +3.8], `whole3` +0.8 [−1.6, +3.2]. More rounds of this gate are not the way to repair long questions, and this line ends. A gain of 1 or 2 points would be too small for this test to show.
- **On questions of mixed length there is no sign of a gain either.** On the 160 selection questions, one draw, `local3` is 5.9 points below the base [−10.9, −1.2] and `whole3` 4.7 [−10.3, +0.6]. Both passed the check, which only catches broken models. `gate2_close` is 2.1 below [−5.9, +1.9] on the same questions; `local3` against it is −3.9 [−9.4, +1.3].
- **The mistakes do not sit where training changed the model most.** They are spread evenly over the thinking. The model differs from the base as much there as at the same depth of other wrong replies (ratio 1.03 [0.83, 1.24]).

**A hint, not a result:** code comes close to the base while maths does not, and maths is also shortened far more (43% against 19%). No rule covered this split. Maths replies may simply be cut too much.

### Fine-tuning on the shortest right replies: almost no saving (round short1, 30 and 31 December)

The simplest other way to make a model shorter with its own words, and the kind of step to which Chleba/jepa_rsi_llm owes its largest saving. The base answered 625 training questions eight times. Where at least four of the eight were right, it was fine-tuned on the two shortest right ones, for maths none shorter than 0.7 times the question's average. Where fewer were right, it was trained on one right reply of middle length. No prompt and no second model is involved. Plan and rules were written before any reply (`rounds/short1/PLAN.md`).

**Verdict: stopped at the check, because none of the three saved models saves 10% of the tokens.** 160 held-out selection questions, two draws:

| Model | Tokens saved [95%] | Points against the base [95%] | Change of the weights |
|---|---|---|---:|
| After pass 1 | 0.2% [−4.6, 5.0] | +0.3 [−3.4, +4.1] | 5.4 |
| After pass 2 | 3.6% [−1.6, 8.6] | 0.0 [−3.8, +4.1] | 9.2 |
| After pass 3 | 4.2% [−0.5, 8.9] | −1.6 [−5.9, +2.8] | 13.4 |
| `gate2_close`, for comparison | 30.0% [25.0, 35.1] | −2.1 [−5.9, +1.9] | 6.0 |

- **The training had an effect, but a small one.** After pass 3 a typical reply is 8% shorter [3, 12], most of all on tasks with explicit constraints (23%), and a typical long reply also by 8% [2, 14]. The total, which depends mostly on the longest replies, falls by only 4%.
- **It was not too little training.** Pass 3 moved the weights more than twice as far as `gate2_close`. More passes mostly fit the training replies themselves: the error per token on them fell from 0.29 to 0.24, while the saving grew by 0.6 points.
- **The likely reason, not tested:** the chosen replies were 14 to 38% shorter than average, depending on the task, but picking two of eight says little about which steps to leave out. The gate's target says something about every token.
- **It does not speak against the other repository's result.** Its model, its cap of 4k to 12k tokens and its weighting of the training replies all differ from ours.

## 8. What to expect, and what would prove me wrong

**Realistic target on 4B: 15–25% fewer thinking tokens at every length, with accuracy within noise.** CRISP gets 17–20% on AIME-level problems, and the model's own spread suggests about 20% is reachable. Do not expect the 60% headline of the short tasks. 27B has more slack, and ThinkingCap's 20–30% on hard maths and code is a sensible reference there.

**Outcome on 4B:** 29% of all tokens and 25% at ≥8k, so somewhat more than expected. Accuracy is within noise overall, but 3.8 points [1.2, 6.5] lower on 390 new long questions, so the target is met for length and not for accuracy at every length. The third round did not change that.

**Next step:** the third round of the gate, proposed here on 24 December, did not help (round local1), and neither did fine-tuning on the shortest right replies (short1). What is left to ask of `gate2_close` is whether a weaker version of it keeps the accuracy: the same change of the weights at half strength, on the same 390 questions. That needs no training. These questions have tested three models so far. They stay valid as long as nothing is trained or chosen on them.

The diagnosis is wrong if:
- the concise prompts alone give a slope well below 1, because the model then also treats brevity as a length;
- the unpinned student generalises as well as the pinned one, because the closing token was then not the problem;
- a student trained below 8k collapses above 8k even with pinned closing.

**Main risks.** Concise prompting may not shorten Qwen3-4B's long traces enough. Hard maths loses accuracy first in almost every source. The combined teacher is not a model that has ever been run, so check a few of its samples by eye before training. **This one happened:** the pinned and amplified teacher put its mass on stray tokens at the end of the thinking (section 7).

## 9. Reproduce

Stage 0a: `prompt_screen.py prepare --round r1` on the laptop, `prompt_screen.sh r1` on the GPU box (about 1 h for 3.5M tokens), `prompt_screen.py report` anywhere. Stages 0c and 1: `distill.py score` and `distill.py train` on the GPU box, started with `after.sh`.

Later rounds, with the plan of each in `rounds/<round>/PLAN.md`:

- **Student replies for training** (r5, r8): `prepare --training --adapters <model>/step50`. Training questions never enter an evaluation.
- **Gated training:** `distill.py train --start <adapter> --replies <rounds> --a 1 --a-by math=2,code=2,choice=2 --close prompt --cap 2 --stop-weight 0.2 --answer-weight 0.5`. The exact commands of both repaired models are in `rounds/close.sh`, about 19 and 28 minutes on the RTX.
- **Guard questions** (r6, r7, r10): `prepare --guard --adapters …`, then `guard.py --round r10 --control-round r6`.
- **Open replies:** `open_thinking.py` finds the token where a student fails to close; `pin_target.py` shows the training target at that place.
- **Length transfer** (r14): training with `--max-thinking 8000`; numbers in `rounds/r14/result.txt`.
- **Final comparison** (r12, r13): `verdict.py --rounds r12,r13`, which also applies the written rules.
- **Long questions** (long1, long2): `long_test.py prepare --round long1`, then `long2`, then `long_test.py report`. The commands are at the top of the script; the output is in `rounds/long2/result.txt`.
- **Correction at the mistake** (local1): `local_gate.sh` runs every step, `local_gate_extra.sh` adds the second set of replies. Together about 19 h on the RTX; the output is in `rounds/local1/result.txt`.
- **Shortest right replies** (short1): `shortest_sft.sh` runs every step, about 10 h on the RTX up to the check; the output is in `rounds/short1/result.txt`.

**Without the raw output:** `rounds/replies.csv` has one row per scored reply of every round and of the stored base draws (not the continuations used to locate mistakes in local1), with lengths and grading but no text (`export_replies.py` writes it). The accuracy and token numbers of section 7 can be recomputed from it. Training logs and the token scores of stage 0c are in `rounds/distill/`.

Run from the repository root. These only read `runs/stop_v3`:
`slope.py` (section 1), `markers.py` (2.2), `headroom.py` and `decomp.py` (2.4), `noise.py` (2.7), `mine.py` (section 4). `weight_delta.py` and `st.py` fetch public weights for section 3. The ratio in 2.5 was computed from `experiments/long_reasoning/rl_reward.py`; the weight changes there are the norm of the scaled product of the two LoRA matrices over all layers, for run 07 at step 50 and run 08 at step 40. Suffix share and closing probabilities come from the 14 December audit (`analysis/long_audit`).
