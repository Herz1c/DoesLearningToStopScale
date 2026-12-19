# Does learning to stop scale? Qwen3-4B on long reasoning

Experiments 01–09 · 14–19 December 2026 · Development results

**No method met both the cost and accuracy requirements.** Equal weighting of the first closing tag saved about two thirds of generated tokens but lost accuracy, especially on code and math. The most accurate reinforcement learning (RL) checkpoint got 21 more answers right than the base and used 2,142 more tokens across 800 responses.

[All development scores in one CSV](summary.csv) · [Eight RL checkpoints](rl-final/RESULTS.md) · [Paired step 50 comparisons](rl-final/endpoint50-contrasts.csv)

## What we measured

The shared development set contains 200 questions, 40 each in choice, code, constraint following, math and tool use. We drew four answers per question. A correct answer had to finish and pass strict grading. Paid tokens count all generated tokens, including answers and any extra probes. Positive savings mean fewer tokens than the base. Accuracy changes are in percentage points (pp).

To qualify, a method had to save at least **10%** of paid tokens, lose at most **1 pp** overall and lose at most **3 pp** in every domain and eligible length group. We grouped questions by the base model's mean thinking length. The three groups contained 113 questions below 2k tokens, 42 from 2k to below 8k and 45 from 8k to 32k.

## 01–06 · Reader, controller and supervised training

**01 · [Reader pilot](reader.csv).** On a separate set of 120 questions, all 240 natural responses finished with one closing tag. Forcing the answer at the natural end passed the pilot with answer limits of 4,096 tokens for math, 2,048 for code and 256 for choice. Forcing an answer at the first eligible paragraph boundary instead cost 26.25 pp on math and 25.63 pp on code, including natural fallbacks.

| Method | Correct / 800 | Accuracy | Change (pp) | Paid tokens saved |
|---|---:|---:|---:|---:|
| Base | 605 | 75.625% | — | — |
| [02 · Controller](e1.md) | 610 | 76.250% | +0.625 | −0.28% |
| [03 · Trace control](development.md) | 610 | 76.250% | +0.625 | 7.48% |
| [04 · Equal weight on first close](e2b.md) | 512 | 64.000% | −11.625 | 69.54% |
| [05 · Conservative labels](e2c.md) | 602 | 75.250% | −0.375 | 4.67% |
| [06 · Equal weight and conservative labels](e2d.md) | 547 | 68.375% | −7.250 | 65.94% |

The controller forced an exit on 18 responses, all in code. The trace control gained five correct answers overall but lost 4.76 pp on medium-length questions. The combined method closed before 2k tokens on 747 of 800 responses, up from 447 for the base. On the longest questions it lost 18.33 pp.

### Checks on the training data

- [Original pair](original-pair-contrasts.csv) · Runs 03 and 04 used the same 1,020 training traces. Equal weighting reduced accuracy by 12.25 pp relative to 03.
- [Matched comparison](factorial-contrasts.csv) · Two rows lacked valid replacements. We retrained the [trace control](e2a_matched.md) and [equal-weight control](e2b_matched.md) on the same 1,018 keys as 05 and 06. With equal weighting, conservative labels recovered 0.625 pp (95% interval −1.75 to +3.00).
- [Fresh answers](sensitivity-contrasts.csv) · Both label rules used the same 2,624 new draws at 656 cuts. The [original rule](e2a_fresh.md) scored 594/800 and saved 2.60%. The [conservative rule](e2c_fresh.md) scored 608/800 and used 0.38% more tokens than the base.

[Label counts](labels.csv) · [Training weights](weights.csv) · [Matched scores](factorial.csv) · [Fresh-answer scores](sensitivity.csv)

## 07–08 · Reinforcement learning

Both runs started from the base and trained for 50 updates with 16 questions and eight samples per question. Experiment 07 used correctness rewards. Experiment 08 added up to 0.05 for shorter eligible correct answers when at least four eligible successes differed in length. The bonus distinguished answers in 595 of 800 training groups. [Training statistics](e3_comparison.csv) are separate from the development scores below.

| Step | 07 control correct / 800 | 07 paid saved | 08 efficiency correct / 800 | 08 paid saved |
|---:|---:|---:|---:|---:|
| 20 | [615](rl-final/e3a_step20.md) | −2.47% | [620](rl-final/e3b_step20.md) | −2.39% |
| 30 | [614](rl-final/e3a_step30.md) | −3.31% | [611](rl-final/e3b_step30.md) | −4.61% |
| 40 | [609](rl-final/e3a_step40.md) | −0.99% | [626](rl-final/e3b_step40.md) | −0.05% |
| 50 | [616](rl-final/e3a_step50.md) | −3.46% | [610](rl-final/e3b_step50.md) | −1.94% |

**Planned comparison at step 50.** Efficiency RL scored 0.75 pp below control (95% interval −2.625 to +1.125). Savings relative to the common base improved by 1.52 pp (−1.68 to +4.47). Both intervals include zero.

**Best observed accuracy.** At step 40, efficiency RL reached 78.25% and used 4,246,453 paid tokens against 4,244,311 for the base. The longest group accounted for 17 of the 21 net gains, rising from 93 to 110 correct out of 180. We identified this result after comparing eight checkpoints. It needs independent confirmation before making a generalization claim.

**Training caveats.** Before 08 we corrected the reward parser to allow a single initial thinking tag. This did not change 07's control rewards. The original 07 logs cannot recover corrected eligibility counts. After a memory failure in 08, we restored the adapter and optimizer at step 18 and reseeded dropout because the original random state was unavailable. Training switched from H200 to RTX after step 35. All eight RL evaluations used the same RTX.

## 09 · Selection

**No finalist qualified.** The confirmation set stayed sealed. Restricted replication and the 27B follow-up did not run under this protocol.

Each linked scorecard includes domain and length results, paired gains and losses, and links to the underlying aggregates. The 95% intervals use 10,000 paired question resamples within domain, keeping each question's draws together. They describe development uncertainty for the trained models. They do not account for training seed variation or selection across checkpoints. The controller ran on a different GPU from the shared base, which limits attribution of small differences.

The release contains aggregate results only. The reader pilot and training statistics have their own denominators. The summary CSV covers the shared development comparison, including the base, four follow-up controls and all RL checkpoints.
