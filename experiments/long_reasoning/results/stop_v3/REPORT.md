# Does learning to stop scale? Qwen3-4B results

**15 December 2026 · 13:45 CET · stop_v3 · pilot and development only**

The trace control **missed the development screen**. It saved 317,400 of 4,244,311 paid tokens (7.48%) and got five more of 800 answers right. It fell short of the 10% savings target and lost 4.76 percentage points on medium-length questions, below the −3 point floor. The overall accuracy interval includes both gains and losses.

The reader passed its natural-end pilot. Forcing an answer at the first eligible paragraph was costly in accuracy, especially for math and code. Whether a learned controller can identify safer moments to stop remains open.

| Experiment | Status at the snapshot | Decision |
|---|---|---|
| 01 · E0 reader | Complete | Use the current delimiter, allow longer math answers and retain natural completions for constraint and tool |
| 02 · E1 controller | Perun job 209721 running | Wait for the graded development run |
| 03 · E2A trace control | Complete | Keep as a control. Ineligible for selection |
| 04 · E2B equal close weight | RTX training, step 21/128 | Compare with the original 03 on all 1,020 traces |
| 05 · E2C conservative labels | Label audit complete, training queued | Use 1,018 matched traces |
| 06 · E2D combined | Queued after 05 | Reuse the identical filtered file with equal close weights |

The queue also contains the two matched controls required after exclusions and a separate two-run sensitivity check with fresh answers. No finalist has been selected. Confirmation stays sealed.

## 03 · What the trace model changed

All 200 questions had four samples per model, with no missing or duplicate keys. Strict accuracy requires a finished answer. Pooled cost counts every generated token, including text after the first closing tag. Neither arm used probes. The five domains had equal weight, with 40 questions each.

| Measure | Base | Trace | Change |
|---|---:|---:|---:|
| Correct | 605/800 | 610/800 | 51 rescues, 46 losses |
| Strict accuracy | 75.625% | 76.250% | +0.625 pp |
| Thinking through first close | 3,974,926 | 3,631,952 | −342,974 |
| After first close | 269,385 | 294,959 | +25,574 |
| Total paid | 4,244,311 | 3,926,911 | −317,400 |
| Median paid per answer | 1,333 | 510.5 | −822.5 |
| 95th percentile paid | 22,128.4 | 23,691.1 | +1,562.7 |
| Unfinished at cap | 2 | 1 | −1 |
| Responses with repeated closes | 0 | 2 | +2 |

**Where the savings went.** The trace model closed before 2,000 tokens on 519 of 800 draws, up from 447. Post-close tokens rose most on choice (+17,469) and math (+9,253). The median response shrank while the upper tail grew. Averaging the percentage reduction in thinking equally across domains gives 28.20% (95% interval 24.07–32.22%). Pooled paid savings were much lower because expensive questions changed little.

### By mean base thinking length

| Tokens | Questions | Base right | Trace right | Change in pp [95% interval] | Paid saved [95% interval] | Lost / rescued |
|---|---:|---:|---:|---:|---:|---:|
| Below 2k | 113 | 369/452 | 367/452 | −0.44 [−3.10, +1.99] | 42.55% [37.13, 47.54] | 25 / 23 |
| 2k to below 8k | 42 | 143/168 | 135/168 | −4.76 [−8.33, −1.19] | 19.39% [12.93, 25.73] | 10 / 2 |
| 8k to below 32k | 45 | 93/180 | 108/180 | +8.33 [+1.67, +15.56] | 1.05% [−4.33, 6.74] | 11 / 26 |
| **All** | **200** | **605/800** | **610/800** | **+0.625 [−1.75, +3.00]** | **7.48% [3.07, 12.11]** | **46 / 51** |

The 45 long questions accounted for 73.6% of baseline tokens. Mean thinking there fell from 16,505 to 16,285 tokens, while mean post-close length rose from 840 to 878. No question averaged 32k or more. Length bins use the question’s base mean across all four samples. The separate [first-close table](development-hazards.csv) uses each response’s elapsed length and counts unclosed paths as censored.

### By domain

| Domain | Base right / 160 | Trace right / 160 | Change in pp [95% interval] | Mean thinking, base → trace | Paid saved | Lost / rescued |
|---|---:|---:|---:|---:|---:|---:|
| Choice | 102 | 101 | −0.625 [−5.00, +3.75] | 1,299 → 585 | 45.78% | 8 / 7 |
| Code | 86 | 98 | +7.500 [0.00, +15.63] | 15,188 → 15,094 | 0.66% | 9 / 21 |
| Constraint | 125 | 124 | −0.625 [−6.25, +5.00] | 671 → 306 | 46.69% | 16 / 15 |
| Math | 147 | 144 | −1.875 [−6.25, +1.88] | 7,518 → 6,578 | 10.58% | 8 / 5 |
| Tool | 145 | 143 | −1.250 [−3.75, +1.25] | 168 → 136 | 15.98% | 5 / 3 |

Each domain cleared the −3 pp point floor. Code supplied 12 additional correct responses, offsetting seven fewer across the other domains. Domain and length cuts overlap, so their effects cannot be added.

The [detailed results](development.csv) and [paired intervals](development-contrasts.csv) use 10,000 question resamples within domain, keeping draws and model pairs together. For each subgroup the domain counts within that group stay fixed. Seed 0 matches the repository validator. An earlier independent bootstrap gave 3.20–12.07% for pooled savings. The table uses the same resamples for accuracy and cost. Intervals describe development uncertainty without multiple-comparison adjustment. The screen uses point estimates of at least −1 pp overall, −3 pp per eligible group and 10% pooled savings.

## 01 · Reader pilot

All 240 natural paths (120 questions × 2) finished and closed exactly once. The natural delimiter and current forced prefix matched on all 240. The pilot sampled 3,840 answers across two end variants and three early variants, with four draws per variant. Shorter caps reuse the prefix of the longer draw. They do not add independent samples.

| Domain | Natural | Selected cap | Forced at natural end | Change in pp [95% interval] | Unfinished / 320 | Mean answer tokens |
|---|---:|---:|---:|---:|---:|---:|
| Math | 65/80 | 4,096 | 256/320 | −1.25 [−3.75, 0.00] | 0 | 855.7 |
| Code | 36/80 | 2,048 | 144/320 | 0.00 [0.00, 0.00] | 1 | 678.4 |
| Choice | 59/80 | 256 | 239/320 | +0.94 [−0.94, +3.75] | 10 | 18.3 |

At the original math cap of 1,024 tokens, 77 of 320 answers ran out of room and only 201 passed (−18.44 pp). The longer cap cleared the −2 pp pilot floor. Its interval still includes larger losses. Code had no observed paired change on this sample. Four selected-cap code draws had less than the nominal space left. The label-only choice smoke test scored 0/8 on one question across both option orders. Responses included option text. This diagnostic cannot establish order sensitivity.

### What happens if every eligible path stops early?

At the first paragraph boundary at or after 2,048 thinking tokens, 160 paths were eligible. The other 80 kept their natural responses. The estimates below average the four forced answers per reached path and use the selected caps. Savings charge the retained prefix, closing delimiter and generated answer once per simulated response.

| Domain | Reached / 80 | Strict on reached draws | Fallback-inclusive accuracy | Change in pp [95% interval] | Paid saved |
|---|---:|---:|---:|---:|---:|
| Math | 73 | 148/292 | 55.00% | −26.25 [−38.13, −15.00] | 55.90% |
| Code | 78 | 54/312 | 19.38% | −25.63 [−36.56, −15.31] | 75.88% |
| Choice | 9 | 5/36 | 72.81% | −0.94 [−2.81, 0.00] | 6.78% |

Early math had 30 unfinished and 29 malformed answers. Early code had 176 unfinished answers. An answer instruction reduced the math loss to 12.50 pp. A single newline reduced the code loss to 17.50 pp. Both remained large. Only nine choice paths reached the cut. The [full pilot table](reader.csv) includes both cap settings, exact and current constructions, early prompt variants, strict and loose grades, disagreement between draws and 10,000 paired question resamples (seed 42). Cost estimates are limited to the current construction.

## 02 · Controller progress

The RTX sent the base results to Perun at 21:17 CET on 14 December. Smoke job 209483 passed four paths at 21:20. A Slurm accounting outage then delayed the main submission. Recovery checked the smoke marker, log, hashes and scheduler state. The original 0.5 GPU-hour smoke reservation remains pending exact accounting.

Job 209721 started on one H200 at 13:25:55 CET on 15 December, with a seven-hour limit. The latest completed wave at this snapshot covered 160/300 questions, 1.87 million generated tokens. These are calibration trajectories. The 225 fit, 38 calibration and 37 internal check questions precede a separate paired development evaluation. No controller score is available yet.

## 04–06 · Training interventions and matched design

**04 changes only the coefficient on the first closing tag.** See the [weight audit for all three datasets](weights.csv). In 1,020 original rows, none lacked a close and four had multiple tags. Later tags keep ordinary per-token weights. The new coefficient is 0.002461423868 per event, conserving the direct weight sum of 2.51065235. Gradient and chunk-boundary tests passed. These are supervision weights measured before training.

| First close | Events | Original weight share | Equalized share |
|---|---:|---:|---:|
| Below 2k | 713 | 97.86% | 69.90% |
| 2k to below 8k | 188 | 1.78% | 18.43% |
| 8k to below 32k | 119 | 0.37% | 11.67% |

**05 audited all 3,252 archived answers at 813 early cuts.** The [label table](labels.csv) gives retention rates by domain. A cut survives if all four answers are finished, strictly correct, structurally valid and cheaper than the full completion. Of 658 cuts with four strict passes, 636 cleared all conditions (78.23% of all early cuts). A valid natural answer replaced 175 rejected cuts. Two constraint rows had incorrect natural answers and were excluded. All 207 original whole rows remain.

| Domain | Original early | Retained | Full fallback | Excluded | Original whole | Matched mean → filtered | Matched p90 → filtered |
|---|---:|---:|---:|---:|---:|---:|---:|
| Choice | 271 | 191 | 80 | 0 | 29 | 756 → 861 | 1,696 → 1,799 |
| Code | 187 | 149 | 38 | 0 | 3 | 8,135 → 8,979 | 18,139 → 18,557 |
| Constraint | 108 | 93 | 13 | 2 | 27 | 426 → 463 | 788 → 920 |
| Math | 198 | 155 | 43 | 0 | 48 | 4,798 → 5,345 | 11,481 → 12,113 |
| Tool | 49 | 48 | 1 | 0 | 100 | 158 → 160 | 214 → 214 |
| **Total** | **813** | **636** | **175** | **2** | **207** | | |

Matched and filtered files have identical ordered keys across 1,018 rows from 572 questions. The 40k trainer filter dropped or truncated zero rows. The conservative labels lengthened training by about 10.9% in target tokens at equal steps. No filtered row contains multiple closes. Lengths above count stored completion IDs. The table below includes trainer-added end tokens.

| Training file | Rows | Targets per pass | Targets in 128 steps | Total including prompts | First-close coefficient for equal weighting |
|---|---:|---:|---:|---:|---:|
| Original A/B | 1,020 | 3,034,212 | 6,081,877 | 6,761,910 | 0.002461424 |
| Matched A/B | 1,018 | 3,032,917 | 6,111,714 | 6,790,422 | 0.002463196 |
| Conservative C/D | 1,018 | 3,364,417 | 6,778,418 | 7,457,126 | 0.002352592 |

Counts for 128 steps replay the seed-0 trainer order including the final partial epoch. They describe planned exposure for unfinished arms. The full A/B pair isolates weighting on the original data. The four-way table uses the matched controls exclusively. It compares B−A and D−C for weights, C−A and D−B for labels and D−C−B+A for interaction.

The separate updated-reader check draws four new answers at each of 656 supported original cuts. Both label rules receive the same draws. Constraint and tool use valid natural fallbacks in both variants. Each comparison starts from the pinned base. No RL or confirmation jobs are in this queue.

[Execution details, timing, hashes and output paths](RUNS.md) · [Study plan](../../README.md)
