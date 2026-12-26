# How to shorten reasoning without losing the hard questions

**Research note | 14 December 2026 | exploratory, after the registered runs**

**Recommendation. Keep the base model’s ability to continue intact. First test whether a small external controller can identify low-risk exits on a frozen 4B model. In parallel, isolate two training effects with a matched supervised experiment.** Only return to 27B when a candidate saves paid tokens and passes both 4B tests. The evidence supports a change in supervision and measurement. It does not yet establish a winning policy.

The most useful result is that the models still allocate more tokens to harder-looking questions. On LiveCodeBench the rank correlation between question-mean base and short-adapter thinking is **0.87**, yet the adapter’s 90th percentile is just **2,831** tokens against **75,837**. It often orders questions sensibly while operating on a disastrously compressed scale. A better question for training is *what happens if we answer from this exact prefix instead of continuing?* A difficulty class alone cannot tell whether this particular attempt has found a solution.

## 1. Evidence and scope

I inspected the repository, registration, trainers, grading paths, run summaries, and local result bundles. I recomputed the tables linked below from saved records where available. No new model generations, model updates or external benchmark submissions were made. Percentages in CSV files are fractions. In text, pp means percentage points. The different studies use different aggregation rules.

| Evidence | What it establishes | Limit |
|---|---|---|
| [Short 27B](short.csv), step 2 base and step 3 SFT and two GRPO evaluations | A loss exists before the long benchmarks | 4,096 cap except MBPP+ at 8,192, T=0.6. Earlier sizes rely on [project results](../../README.md) |
| [27B reference](reference.csv), T=1, cap 253,952 | Severe transfer failure on math, programming and constraints | GPQA base only. Some code grades in the archive predate corrections |
| [Pilot validation](validation.csv), each size, 300 questions × 4 draws × 3 policies | Domain, length and format effects | Five domains × 60 questions. 4B cap 32,768 and 27B cap 65,536 |
| [Calibration](calibration.csv), 962 questions × 2 per size | Which examples and cuts reach training | Hindsight sampling, at most 12 cuts, two forced draws per cut |
| [Online selection](online.csv), 160 questions, 2 base and 4 draws per candidate checkpoint | Neither candidate passed selection | No validation or held-out-length outcome for either |
| [Entropy diagnostic](entropy.csv), 140 questions × 2 × 3 policies | Direct 4B GPQA evidence, plus small math sets | 100 GPQA, 20 GSM8K, 20 MATH-500. The viewer contains more GPQA than its original README describes |

**Two gaps matter.** The later reference archive contains 703/792 correct for base 27B on GPQA-Diamond, 88.76% at 15,034 thinking tokens. There is no corresponding adapter row. The [agent harness](../../tc_bench/README.md) describes Terminal-Bench, but I found no paired local episode results. Neither gap permits a numerical claim of regression. For LiveCodeBench, 699 base grades are null in the archive, and the old comparison shows 21.57% vs 1.71%. I use only lengths from those records. The project README reports 92.7% vs 54.0% after regrading. Recreate and archive that corrected pair before publishing a pooled result. The 27B long calibration uses the separate code readout update, not the earlier timeouts.

### Short success already contains the failure

The headline 4B result is 43.7% total tokens saved at −1.05 pp and 27B is 60.4% at +0.04 pp. I split the eight 27B base draws by parity, assigned buckets from one half’s median and measured base accuracy on the other half. I swapped halves and compared both GRPO evaluations. This avoids assigning a question to a bucket with the same base samples that score it.

| Independent base bucket | Base cap rate on scoring half | SFT change | GRPO change |
|---|---:|---:|---:|
| Under 500 | ~0.1% | +0.3 to +0.4 pp | about −0.5 pp |
| 500–2,000 | 2.4–2.6% | −2.5 to −3.5 pp | **−6.1 to −7.2 pp** |
| 2,000+ | 43.0–43.2% | +16.0 to +17.6 pp | +12.6 to +15.2 pp |

These are pooled question means, unlike the benchmark headline. The long tail benefits when an unfinished reply becomes a scorable answer. The middle loses even with independent bucketing. The RL stage intensifies a tradeoff already present after supervision. Repeat with high caps at both temperatures to separate truncation from sampling and distribution shift. Model generation also changes at 27B, so size alone cannot explain transfer.

### Long reasoning separates three failure modes

1. **The scale is wrong.** On HMMT February the short adapter cuts the 90th percentile from 80,748 to 3,325, and accuracy from 93.2% to 41.7%. On IFBench it goes from 82.7% to 45.3%. MMLU-Pro loses only 4.6 pp at 93% less thinking. A common reduction percentage has very different consequences. AIME adapter mean thinking of 5,659 even exceeds its p90 of 2,630 because a few replies run very long.
2. **The domain mix hides damage.** On 27B trace validation, constraint gains of 11.7 pp offset math −8.75 and code −26.25. On 4B trace, code is nearly unchanged at −0.42 pp and math loses 8.33. Question-level rank correlations of thinking remain 0.60 and 0.74 for 27B math and code, 0.71 and 0.83 for 4B. [Splitting base draws](split_buckets.csv) two for length versus two for scoring, averaged over all six splits, leaves 27B trace at −20.7 and −21.2 pp above 8k and 32k respectively. The 4B 2–8k loss is −9.7 pp. The problem survives this check.
3. **Closing the tag changes the output channel.** [Format counts](format.csv) show repeated closing tags in 131/240 4B decision math replies and 210/240 code replies. Math strict accuracy is 36.25% versus 78.75% under the loose answer check, still below base 88.75%. On 27B decision code, 201/240 repeat the tag, post-thinking p90 is 21,827 tokens, and even loose accuracy is 15%. Parser repair alone cannot recover that. On 27B trace code, post-thinking mean rises from 416 to 4,634, with a median of 419. A few very long generations dominate. Score both channels and the tail.

The registered trace savings of 42.6% and 67.3% are equal-domain averages of thinking reductions. **Pooled total generated tokens** fall only 23.6% and 61.2% respectively. Both the weighting and the definition change. The latter is closer to a bill for these exact requests.

## 2. What the training signal actually says

![Short cuts receive most of the closing-token weight, and a correct sample among four overstates one-draw performance](supervision.png)

### Two distinct selection effects

[Long example construction](../../stopping/long_examples.py) requires a closed rollout and two successful forced answers at its end. It searches backward for the suffix where every inspected cut passes twice. Then it chooses the shortest strict success among four extra answers. This discards much of the expensive tail and favors cuts where *some* answer succeeds.

| Base | Eligible traces | Share of thinking they contain | Suffix share within eligible | Suffix share across all thinking |
|---|---:|---:|---:|---:|
| 4B | 1,248/1,924 | 42.4% | 33.8% | **14.3%** |
| 27B | 1,577/1,924 | 61.2% | 61.4% | **37.6%** |

The last column assigns zero savings to ineligible traces. This reconciles the 27B registration’s 38.0% math and 36.9% code with the 38.8% **kept** in selected trace rows. The 4B 33.8% figure uses the conditional denominator. Neither column is a deployable forecast or a hard ceiling. These points depend on future correctness, answer caps, a sparse grid and the grader. A model could also learn to reach the solution earlier.

**Fresh-draw check.** I [regraded the four extra samples](fresh.csv) from the actual chosen early cuts using the repository’s strict math and multiple-choice checks with completion required. They are separate from the two draws used to locate the cut, but they supply training targets. Each row below conditions on the original rollout having at least 8,000 thinking tokens. There are repeated questions.

| Math | Cuts | Natural answer | At least one of four | Single draw | All four | Draws finishing |
|---|---:|---:|---:|---:|---:|---:|
| 4B | 49 | 100% | 100% | **85.2%** | 55.1% | 87.8% |
| 27B | 94 | 100% | 98.9% | **91.8%** | 83.0% | 95.7% |

Thus 4B loses 14.8 pp on these selected prefixes *even with the original reasoning intact*. Of 196 draws, 24 fail to finish and 29 fail overall. The math readout cap is 1,024 tokens. Increasing it might recover some failures while transferring cost to the answer. Measure this first. Across all early math cuts the single-draw rates are 91.9% and 94.0%. This is evidence against treating each selected point as a reliably safe exit. It cannot by itself explain how a trained model changes its own trajectory.

For [another check](replication.csv), choose a correct suffix using one of the two original readouts, test the other and swap roles. Among selected early cuts, held-out code success is 85.3% on 4B and 86.0% on 27B versus 99.6% and 100% at the same traces’ ends. This uses loose grades and a deliberately weaker one-draw selector. The two directions overlap. On 4B math, 247 of 365 traces with an early two-for-two success later fail at least one forced sample. On 27B it is 76 of 386. Sampling, format and genuine revision can all cause reversals.

### The loss amplifies brief examples

[Trace training](../../stopping/train_long.py) averages token cross-entropy **within each completion**, then averages examples. For a row of length L, its single closing token gets coefficient 1/L. A 200-token row contributes 100 times the coefficient on that event of a 20,000-token row. All its other individual tokens receive that scaling too.

I computed [approximate coefficient shares](weights.csv) using the saved completion lengths before optional EOS insertion and trainer filtering. These are loss coefficients, not measured gradient magnitudes. The 27B trainer dropped 11 overlength rows.

| Math | Cuts below 2k | Their close weight | Cuts ≥8k | Their close weight |
|---|---:|---:|---:|---:|
| 4B | 42.1% | **82.6%** | 19.1% | 2.69% |
| 27B | 74.6% | **97.1%** | 7.9% | 0.31% |

This gives a falsifiable explanation for the stronger compression on 27B. Simply adding long source questions leaves few long targets, and those contribute little direct supervision to the closing event. On 27B code, long targets are 32.1% of rows and 2.32% of this weight. Test the normalization separately from label selection.

The decision objective has a different problem. It trains many boundaries after one inferred point as positive and uses KL to discourage earlier exits. At the final logged step the 27B hold positions average 0.152 probability of closing, 4B 0.196. For illustration, a constant conditional hazard of 0.15 leaves only 0.85²⁰ ≈ 3.9% surviving 20 opportunities. Actual hazards vary and those logged averages are teacher-forced. To keep erroneous exits below 1% over 50 equally risky opportunities requires roughly 0.00020 per opportunity. Evaluate the **first** exit across a whole sequence. An accurate boundary classifier alone can still fail that test.

## 3. Why the online candidates barely moved

The [registration](../../PREREGISTRATION.md) requires ≥−1 pp overall and ≥−3 pp in every eligible bucket. None passed. The table uses the original equal-domain overall columns and the raw 48-question long bucket. [Online CSV](online.csv) also gives pooled estimates and paired question bootstrap intervals.

| Candidate | Overall Δ pp | Macro thinking saved | 8–32k Δ pp | 8–32k thinking saved |
|---|---:|---:|---:|---:|
| LASER 20 | −0.59 | −1.4% | −8.85 | 5.3% |
| LASER 30 | +1.05 | −5.5% | −8.85 | 2.7% |
| LASER 40 | −0.94 | −0.8% | −8.33 | 2.7% |
| LASER 50 | +0.98 | −1.8% | −4.69 | 5.4% |
| DPO 2 | +1.79 | 0.9% | −3.125 | 7.2% |
| DPO 4 | −2.24 | −1.3% | −9.38 | 3.7% |
| DPO 6 | −0.87 | −1.1% | −8.33 | 6.3% |
| DPO 8 | +0.57 | 2.9% | −5.73 | 8.0% |

**LASER.** The [target log](laser.csv) contains 800 groups of eight. For the first ten steps all targets equal the cap. Thereafter easy and medium sit at 2,048 and hard stays at 32,768. Only **55/800 groups** contain outputs on both sides of their threshold, zero hard groups. That is an upper bound on groups where the bonus ranks two correct samples differently. The log lacks per-answer correctness for this calculation. The reward can still distinguish correct from wrong. This implementation gave little direct within-question incentive to compress.

**DPO.** The [pair logs](dpo.csv) give 414 shorten pairs and 239 right-over-wrong pairs across 802 questions, 45 optimizer steps. Math has 181 shorten versus 32 correctness pairs, code 54 versus 81. The long brake never fired in eight rounds even though every selection checkpoint missed the long gate. It monitors different noisy training cohorts each round. DPO 2 misses by 0.125 pp, smaller than one candidate outcome’s 0.521 pp contribution. Its long 95% interval is roughly [−8.85,+2.60] pp. Keep the registered verdict. There is no persuasive saving to rescue by rounding. Eight checkpoints on shared questions and a common two-sample baseline are correlated.

## 4. GPQA and the value of checking an answer

On the available 4B diagnostic, the base scores 50.0%, the short GRPO adapter 55.5% and pilot trace 50.5%. Mean total tokens are 7,114, 3,709 and 4,046, respectively. Paired 95% question-bootstrap intervals for accuracy changes are [−0.5,+12.0] pp and [−6.5,+8.0] pp. This is promising for short GRPO at this scale. It does not show a GPQA collapse, prove noninferiority, or establish behavior at 27B. These questions are now exploratory.

I also [isolated longer GPQA attempts](gpqa_length.csv). Use one base draw to identify questions with at least 8k thinking tokens and score the other draw against the mean of both adapter draws, then swap. This gives 71 qualifying assignments on 44 distinct questions. The scoring base averages 10,628 thinking tokens and 29.6% accuracy. GRPO uses 4,924 at 38.0% and trace 4,998 at 35.9%. Clustered intervals for the gains span [−1.4,+18.1] and [−5.4,+18.5] pp. Even this subset does not show the large math-style collapse. Its weak base leaves much less successful reasoning to destroy than on 27B competition math.

There is a measurement problem. At the base model’s natural endpoint, **re-forcing** the answer gives 38.5% mean loose accuracy versus 50% natural strict. GRPO and trace reading the same base endpoints give 46% and 44.5%. On trace’s own endpoints its forced accuracy is just 28.5% against 50.5% natural. Check token-for-token prompt reconstruction, answer caps (256 for choice), repeated tags, sampling, and finished status before interpreting these differences as lost knowledge. The saved forced record retains only the last 400 characters and lacks completion flags. Cross-readout results do not isolate a causal reader effect.

**I ran two offline experiments.**

* [Prediction](entropy_predict.csv). On 12,266 nonterminal base boundaries, predict whether both forced draws are right. Five folds keep all traces of a question together. A small boosted tree gets AUROC 0.476 with elapsed tokens, 0.534 with paragraph mean entropy, 0.500 with elapsed tokens, paragraph length, entropy, surprisal and varentropy, and 0.631 with elapsed tokens, paragraph length, simple conclusion words and counts of A–D mentions. Only 9.29% are positive. Constant prevalence gives Brier ~0.0842 versus 0.0831 for the lexical model. There is little reason to gate on raw entropy here. This does not test hidden-state probes. The features and thresholds were explored on the same diagnostic set.
* [First-exit replay](replay.csv). Start at 512 tokens, scan the stored nonterminal cuts in order and fall back to the original answer when no exit fires. For agreement, extract a strict option line from both stored answer tails and require equal letters. A letter can be wrong. Repeat requires the same agreement on two consecutive cuts. Sparse checks only the first two cuts with a conclusion cue and exactly one distinct option in the last 256 tokens. The full sweep also includes later starts and a no-probe lexical control.

| Policy | Exits / 200 | Base right → wrong | Wrong → right | Accuracy Δ [95%] pp | Gross thinking saved | Forced draws/request | Break-even tokens/draw |
|---|---:|---:|---:|---:|---:|---:|---:|
| First single forced draw | 199 | 84 | 2 | −41 [−50,−32] | 90.7% | 1.0 | 6,291 |
| Agree once | 193 | 15 | 15 | 0 [−6,+6.5] | 50.7% | 46.5 | 75 |
| Agree twice | 161 | 4 | 7 | +1.5 [−1.5,+4.5] | 25.7% | 78.2 | 23 |
| Sparse agreement | 75 | 3 | 3 | 0 [−2.5,+2.5] | 8.1% | 2.69 | 209 |

Break-even divides gross thinking tokens avoided by all forced draws, ignoring prompt recomputation, scheduling and any displaced answer cost. No answer lengths are available here. A 100-token check would already erase the dense agreement gain. The grid was spread retrospectively using final trace length. This is an offline diagnostic, **not an online policy evaluation**. The first check on a saved grid may occur much later than the nominal start. Truncated answer tails may also hide earlier duplicate answer lines. A practical experiment should use fixed online spacing and cheap label logits on a disposable cache branch.

## 5. What to borrow from the literature

**BottleCap AI is a benchmark for behavior.** Its [Qwen3.8 report](https://bottlecapai.com/post/thinkingcap-qwen3-8-27b/) and [model card](https://huggingface.co/bottlecapai/ThinkingCap-Qwen3.8-27B) report a 37.2% mean of benchmark reductions at roughly 0.9 pp macro cost. The ratio of their listed mean token counts, 15,735 to 12,144, gives only 22.8% savings. Workload weights matter. At `xhigh` effort the GPQA result is 12,772 → 7,267 thinking tokens and 89.93 → 88.04% accuracy. Terminal-Bench 2.1 is 72,871 → 65,092 across the episode and 75.84 → 75.28%. That is **43.1% versus 10.7%** compression. The study is a vendor report. Their [earlier release](https://bottlecapai.com/post/thinkingcap-qwen3-6-27b/) discusses broad difficulty coverage, efficiency rewards and accidental shortening of answers. These sources do not establish an exact 3.8 optimizer, dataset or reward equation. The local online DPO adaptation is a separate hypothesis.

| Research | What I would test here |
|---|---|
| [Hidden-state self-verification](https://arxiv.org/abs/2504.05419) reports intermediate answer correctness signals and 24% fewer tokens in its experiments. | Compare frozen residual-stream features against time and text. Correct now and better off continuing are separate targets. |
| [DTSR](https://arxiv.org/abs/2604.06787) uses reflection cues before sufficiency checks. [Statistical Early Stopping](https://arxiv.org/abs/2602.13935) tracks uncertainty cues sequentially. | Use cues to decide when to spend a probe. Keep them out of the final decision until they beat matched random checks. |
| [When Does Learning to Stop Help?](https://arxiv.org/abs/2606.30852) compares static and learned exits with risk control. Its reported transfer violated the risk target in 18/44 task pairs. | Calibrate whole policies on each workload. Require an advantage over a static budget after pricing probes. Include one-sided loss of previously correct answers. |
| [Early stopping empirical audit](https://arxiv.org/abs/2611.00166) studies reversals, verification expense and continued work in the answer. | Repeat branches at the same prefix to measure decode noise. Track post-close cost and inspect justification quality. |
| [LASER-D](https://arxiv.org/abs/2505.15612) adapts length thresholds. [ThinkPrune](https://arxiv.org/abs/2504.01296) iteratively tightens limits. [L1](https://arxiv.org/abs/2503.04697) conditions length on requested budget. | Compare conditional effort and gradual compression against global pressure. Log how often a bonus actually changes the ranking of correct siblings. |
| [Adaptive Latent Agentic Reasoning](https://arxiv.org/abs/2606.02871) separates routine turns from ones requiring explicit reasoning. | Start with a simple per-turn effort router. Its search and tool-use results are not Terminal-Bench evidence. |

## 6. Proposed experiments in order

These are proposed choices for a new registration. Keep the existing failures and gates intact. The pilot trained on the full calibration pool, including later online selection questions. Do not select a pilot retrain on those same questions. Use fresh, deduplicated development and confirmation questions, keeping all draws, variants and related problems together. Keep the public tests out of optimization.

### E0. Validate the intervention before paying for training

* Start on 4B with 120 new questions, 40 each of math, code and science choice. Stratify with independent base draws for 2–8k and ≥8k where possible. Retain a short control stratum. Log failure to fill a stratum. Sample two full base paths per question with the registered sampler.
* At the natural end replay the **exact token prefix** through the generated closing tag and observed delimiter, then compare with the current forced construction. Assert ID equality where expected. Vary only the answer cap, current versus 4× current within context. Use four draws, reuse the longer sample’s prefix to estimate the shorter cap when semantics allow. Include unforced resampling as a noise control. Record prompt hash, model revision, sample, branch, unique seed, cut, emitted token IDs, finish reason, every closing tag, strict/loose grade, judge error, answer tokens and time.
* At one earlier boundary per path compare the existing blank-line close against a natural newline reconstruction and a short answer instruction. For multiple choice include a constrained one-letter readout with raw option log probabilities and shuffled option order. Detect invalid answers explicitly. For code, allow enough room to emit the program. Run grading after generation in the project sandbox and independently repeat timeouts.
* First pass needs at most 240 × 5 × 4 = 4,800 answer draws for two end and three early variants if shorter caps are derived. Log actual token cost. Treat 120 questions as troubleshooting, not a 1 pp test. If the own-end gap exceeds 2 pp, investigate the dominant error categories and expand the sample before using those labels. If longer answers erase net savings, drop that exit family.

### E1. Frozen-base test of whether the state predicts the value of continuing

This is my first choice for the main study. Preserve natural generation by default and branch only for a proposed exit. For initial feature development use existing calibration prefixes. For a live test collect new boundaries at the first natural paragraph after 1k, 2k, 4k, 8k, 16k and 24k, stopping naturally if earlier. Add a matched number of uniformly sampled eligible paragraphs as a control. Do not use percent-through-trace, eventual length, future successes, or gold grades at inference.

1. For a cost-controlled pilot sample 300 questions across math, code, choice and constraints. Use two trajectories and two online-eligible cuts per trajectory. At each cut fork four stop answers with the E0 reader and use the logged continuation plus one independently sampled continuation. This is 4,800 stop draws and 1,200 extra continuations at full coverage. At 8k remaining tokens per continuation and 400 tokens per answer the incremental decode budget is about 11.5M tokens, excluding initial traces and prefill. Measure the first 10% and revise the estimate. Use more repeats preferentially where outcomes disagree, retaining a uniform evaluation sample.
2. At prefix x estimate **loss risk** P(continue correct, stop wrong | x), **rescue** P(continue wrong, stop correct | x), and expected net tokens avoided including answers and failed probes. With independent branches and sample success rates c and s, targets are c(1−s), (1−c)s and the cost difference. Their difference in risk is c−s. Independent draws measure disagreement even for an unchanged policy. Include continuation versus continuation and report that noise floor. Never count branch pairs as independent questions.
3. Fit time/domain only, lexical cues, entropy features, then a regularized linear probe using the frozen states at 50%, 75% and 100% depth at the last prefix token and mean over the last 32. Add a shallow MLP only if linear features help. On choice, ablate the option margin, margin change and agreement across two spaced cuts. Measure calibration, recall of costly mistakes, and within-question comparisons at matched time. Shuffle features within time/domain to test the shortcut hypothesis.
4. Evaluate the entire first-exit trajectory. A conservative candidate exits only if predicted savings exceed all check costs, estimated loss risk is below a calibrated threshold and two consecutive checks support exit. Otherwise the base continues untouched. Limit costly branches to two per request. Preserve the continuation KV cache and discard probe text on rejection. Validate the two-check requirement against one check at equal realized risk. For code, use a hidden-state gate first. Repeated full program synthesis can cost more than finishing.
5. On a separate calibration set compare base, lower native effort where supported, a fixed budget with reserved answer space, a domain-specific static budget, random matched exits, time-only and the best learned rule. Evaluate a finite threshold grid, correct for selection across policies or use an untouched final test. Pick the cheapest passing policy. Report total generated tokens, time to completion, throughput and p95 under the same batching and cache conditions. If state features cannot beat time-only at equal risk, choose the simpler passing control or keep the base.

### E2. Matched 2 × 2 supervised ablation

Run this if a single deployable adapter matters. Train from base, with only the training partition, identical order, LoRA settings, optimization steps and evaluation seeds. Compare at matched total training tokens as a sensitivity check. Log teacher-forced close probabilities and realized first-exit hazards by domain and elapsed length.

| | Current cut labels | Conservative cut labels |
|---|---|---|
| Current per-example mean CE | Reproduction control | Label effect |
| Separate closing-token term | Weight effect | Combined change |

For the weight arm, remove the one valid closing target from ordinary CE and add its CE back with a constant coefficient equal to the training mean of 1/L. Keep the other token coefficients unchanged. Match expected total close weight. For the label arm, start from the same natural traces. Require four of four fresh strict, finished successes, positive total savings and no repeated tag. If that fails, retain the original correct full trace. Use another unseen draw set for evaluation. Four of four is a filter, not statistical proof of safety. Keep a fixed set of original long correct trajectories across arms. Unsuccessful paths are useful for risk estimation and KL preservation, not imitation of wrong answers.

A second ablation can cap the proposed reduction per example at 20% by moving to a later verified boundary and keep at least half the long examples uncut. These are starting hypotheses. If close weighting repairs tail lengths but costs all savings, target selective continuation with E1. If every trained variant drifts, compare an inference-only controller with an adapter disabled until a candidate exit. Rescore any switched prefix with consistent cache semantics.

### E3. If stopping has too little headroom, compress the work itself

Early exit can remove a redundant suffix. It cannot remove a long detour before the first solution. If E1 finds little useful suffix after costs, generate eight natural solutions per training question and select **complete** successful alternatives. Use a randomized effort condition including an untouched full-effort mode. For stable groups with at least four clean successes, give a small bounded within-question reward based on total-length rank among successes, e.g. 1 + 0.05 × rank where shortest gets 1 and longest 0 for rank. Wrong answers get zero. Keep the bonus off on unstable groups, anchor to the full-effort policy with KL, and preserve long correct versus short wrong comparisons. Log advantage normalization because even a small bonus can dominate if divided by a tiny group standard deviation. Compare to correctness-only RL with equal updates. Require the distribution of successful costs to shift left without a drop in long completion or verification quality. Measure the actual fraction of mixed-length successes and gradient contribution by difficulty before scaling.

### E4. Treat Terminal-Bench as an episode

Use separate benign development tasks with a reproducible sandbox and fixed harness. Classify turns from observable state before generation. Test lower effort only for routine inspection and straightforward follow-up after successful checks. Preserve full effort for planning, unfamiliar errors, failed tests, recovery, ambiguous outputs and final verification. Revert to full effort after the first failed action or repeated observation. Compare full, uniformly low and routed effort on the same tasks and seeds. Keep environment, timeouts, tool-output truncation and agent identical. A shorter reasoning turn must never directly mark an episode solved.

Measure task success, total thinking, other output, input and tool context, calls, retries, elapsed time, timeouts and missed verification. Use paired task-level intervals. A 20% per-turn reduction with 25% more turns saves nothing at equal turn cost. Start with **5–10% episode savings** as a hypothesis. Reserve Terminal-Bench for confirmation. Do not mix its episode length with single-response buckets.

## 7. Decision rule and cost of evidence

* Retain the registered 4B criteria of ≥−1 pp overall and ≥−3 pp per sufficiently populated length bucket. Repeat the registered training restriction to questions with base mean <8k, including fitting or calibrating any learned thresholds, then test on longer questions. No promotion on a diagnostic replay. Document any changes prospectively.
* I would add a practical floor of **10% pooled total decode savings** including probes and answers on a declared workload, no domain below −3 pp, and separate reporting of one-sided losses, rescues, caps and format failures. Track short benchmarks under both historical caps and high caps. Publish the domain macro, pooled cost and matched question ratios together. Make 20–30% the next target only after passing the first stage.
* Estimate sample needs from paired question deltas. For one-sided 5% noninferiority at 80% power, true difference zero, approximate n = (2.49 × SD / margin)². With SD 0.20, a 1 pp margin needs ~2,480 questions, 3 pp needs ~276 per protected group before multiple comparisons. Estimate the actual SD by domain and draw count. For 48 questions a single candidate draw can change the verdict. Distinguish screening by the historical point rule from claiming statistical noninferiority. Use fresh questions for confirmation, paired question bootstrap, and independent training seeds for finalists.
* On promotion, run the base, candidate and accessible ThinkingCap weights through the same [local harness](../../tc_bench/README.md), same effort and sampling. Keep the locked reference gate. Report any access or harness mismatch. Compare effort curves at matched accuracy and preserve a full-effort fallback. There is no evidence yet for a universal reduction target.

**Order of spend:** E0 reader checks → E1 cheap baselines and risk probes → E2 only for an integrated adapter → E3 only if the removable suffix is too small. Run E4 as a separate evaluation track. A clean negative result on learned versus static exit at matched risk would still answer an important research question.

## Reproduction

Run [reproduce.sh](reproduce.sh) from the checkout with the original local archives, unpacked entropy viewer and forced JSONL files present. Use Python with numpy, scipy, pandas, scikit-learn, matplotlib and math-verify 0.9.0 with the antlr4_13_2 extra. The scripts read saved data only. They never execute sampled programs. The CSVs contain aggregates only. The short bucket and online CSVs pool questions. Validation accuracy requires finished and strict. Loose grades are recorded as supplied. Bootstrap intervals use 10,000 question resamples with seed 42. The scripts do not reproduce the original GPU training or adjudicate missing benchmark results.
