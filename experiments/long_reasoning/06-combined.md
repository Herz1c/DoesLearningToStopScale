# 06 · E2D · Combine the two fixes

[05](05-conservative-labels.md) → **E2D** → [09 · Consolidate](09-selection.md) · RTX 4–6 h

Use the verified loss option from 04 with **exactly** the conservative file from 05. Start from the original base, not an earlier adapter. Recompute mean inverse completion length on this file. Keep seed 0, batch 16, rank 16, alpha 32, LR 0.0001, two epochs and max length 40k. Save under `$C/e2d` and `$R/logs/e2d.log`.

- [ ] Confirm identical ordered keys across all four arms and equal optimizer steps. Verify E2A/B use the same file hash, as do E2C/D. Log actual tokens and any interruptions.
- [ ] Evaluate with [09](09-selection.md) using `ARM=e2d`. Compare outcomes at the same question IDs, sampler and caps. Use the final checkpoint per arm.
- [ ] Write `$R/e2/factorial.csv` with four rows for each domain and bucket, carrying accuracy, net cost, thought length, post-close length, duplicate tags and cap rate.
- [ ] For each metric report B−A and D−C for weighting, C−A and D−B for labels, and D−C−B+A for interaction. Bootstrap whole questions with matched draws across arms. Do not infer synergy just because D ranks first.

**Decision** — send the E2 table to [09](09-selection.md). For the full schedule wait for E1 and both Perun RL arms before choosing a finalist. For the faster route use E1 and E2 development results to decide whether to add [07–08](07-rl-control.md). Do not open the confirmation split between methods. If all four lose accuracy, preserve the failures and check whether E1's static or frozen policy passed.
