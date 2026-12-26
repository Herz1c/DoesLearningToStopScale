# 08 · E3B · Reward shorter complete solutions

[07](07-rl-control.md) → **E3B** → [09](09-selection.md) · **Perun F3, one H200, 8–10 h**

**Question** — can we compress successful reasoning before the final answer is known? Only 55 of 800 historical LASER groups crossed their length threshold. Use a within-question ranking to test whether a more frequent signal helps.

## Build and verify the reward

Use a separate version of [train_laser.py](../../stopping/train_laser.py). Keep the 07 reward for incorrect, capped and unreadable outputs. Start every correct answer at 1.0. In each eight-sample group:

1. Select strict, finished, readable replies with exactly one close. Count all generated tokens, including the answer. Reject extra tags from the bonus.
2. With fewer than four eligible successes, or no variation in their lengths, use the control reward unchanged.
3. Otherwise assign the shortest eligible success rank 1 and longest 0, evenly spaced in descending length order. Average tied ranks. Add 0.05 × rank to each eligible reward. Keep ordinary group mean-centering without standard deviation scaling.
4. Save per-answer question ID, draw, grade, length, eligibility, rank, bonus and centered advantage. Track groups where two correct answers actually received different rewards.

Unit-test zero successes, three successes, four tied successes, ties at both extremes, a very short wrong answer, repeated tags and a capped answer. A zero multiplier must reproduce 07 rewards and advantages exactly on saved groups. Compare gradients on a tiny batch. Keep the same active-token normalization as 07 and report how the active count changes.

## Run

Restore the Perun environment and data hashes from [00](00-setup.md). Match the verified F2 engine settings (normally `--vllm-memory 0.70 --max-seqs 256`). Use F6 for smoke tests. RTX fallback is 20–30 h with the same RTX configuration as 07. Keep the two RL trainers on the same device type when possible.

- [ ] Start from base with an isolated smoke output. Repeat 07's command settings in the new trainer using the rank reward. The existing `--bonus` flag alone selects a threshold bonus and cannot implement this experiment.
- [ ] Run 50 steps, 16 questions × 8 outputs, seed 0, identical question order, cap, LR, sampler and hardware settings. Save to `$C/e3b`. Avoid simultaneous changes to KL, effort and reward.
- [ ] Save steps 20, 30, 40 and 50. After training, use F4 for both arms together with the common [evaluation](09-selection.md). Compare step 50 directly with E3A step 50 and show the full development curve. Log length distributions for both correct and incorrect answers.
- [ ] Record `$R/e3_comparison.csv` with accuracy, paid tokens, answer length, cap rate, proportion of eligible groups and wall time by domain and base-length bucket.

**Decision** — prefer E3B only if it passes the common screen and improves paid cost over the passing alternatives. If correct paths do not shorten, distinguish absent bonus coverage from ineffective optimization. Further KL or effort-conditioning changes are separate experiments. Proceed to [09](09-selection.md).
