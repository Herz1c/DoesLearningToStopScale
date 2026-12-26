# Overnight results and recovery · 18 December 2026

**07 completed all 50 steps. 08 completed 18 of 50 before a GPU memory failure.** No development result was available at the time of this recovery. The confirmation split remains sealed.

| Training observations | 07, all 50 steps | 07, first 18 | 08, first 18 |
|---|---:|---:|---:|
| Answers | 6,400 | 2,304 | 2,304 |
| Strict correct | 4,643 | 1,642 | 1,623 |
| Generated tokens | 42,784,942 | 14,770,118 | 14,731,762 |
| Responses contributing gradients | 1,848 | 664 | 1,894 |
| Groups with different rewards among correct answers | 0 | 0 | 209 |
| Minutes in training steps | 508.9 | 170.5 | 201.3 |

The first 18 steps used the same question order. The [corrected reward](RL-UPDATE-2026-12-17.md) differentiated correct answers in 209 of 288 groups (72.6%). These are on-policy training samples from changing models. They cannot establish development accuracy or token savings.

## Failure and checkpoint verification

Perun job 212071 finished on 17 December at 17:56 CET. The 08 smoke job 212072 passed with 16 active responses. Job 212073 failed at 21:31 CET while generating step 19. The inference engine requested another 514 MiB with only 284 MiB free. Slurm cancelled dependent evaluation job 212074 before it started. The original automated transfer consequently stopped.

All four 07 checkpoint files and their training records passed the original checksum manifest. The 08 log, adapter and optimizer were preserved separately. The step-18 validation checked every question and draw, all 504 adapter tensors, the AdamW moments and the optimizer step counters. The saved checkpoint lacks the random-number state for dropout. The restart reseeds PyTorch with 180019 at step 19, so exact reproduction of an uninterrupted run is unavailable. The question order, generation seed formula, reward, optimizer state and token limits are unchanged.

## Recovery plan

On 18 December the RTX began scoring 07 at 08:20 CET, starting with step 50. Perun allocated job 212426 at 08:21:55 CET for up to 4.5 hours under F6. This brings conservative reservations to 40 of 50 H200 hours for 4B, including the failed and cancelled reservations. Exact accounting remains pending. The initial recovery worker stalled during engine startup. A replacement within the same allocation uses a separate spawned process and a single CPU math thread.

The [recovery trainer](../../rl_resume.py) releases cached training memory before generation and writes a verified adapter, optimizer, random-number state and log after each step. The [handoff](../../rl_retry_transfer.py) transfers only complete checkpoints. The RTX will finish any remaining steps after the control evaluations, using the planned 0.55 memory fraction and 128 sequence limit in place of the H200 settings of 0.70 and 256. The recovery audit records the device and settings per resumed step. Differences in device and restart history must be considered when interpreting the paired comparison.

The original 08 allocation and its scheduler dependency remain recorded as failed and cancelled. Check the recovery worker log, the latest complete checkpoint and the RTX results before reporting success. Look for `runs/stop_v3/e3/all.ok` and `runs/stop_v3/e3/RESULTS.md` on the RTX after the eight evaluations. [Original run plan](RL-START.md)

At 08:26:52 CET the replacement worker confirmed restoration of the adapter and AdamW state and began generating step 19. This is a startup check. The step had yet to finish at this snapshot.
