# Qwen3-4B · RL run record · 17 December 2026

[Experiments 01–06](FINAL-01-06.md) produced no qualifying candidate. The next comparison tests whether a reward for shorter correct responses changes model behavior relative to an otherwise identical RL control. All training and evaluation inputs are frozen. Confirmation stays sealed.

## Remote jobs

Perun owns the Slurm queue. Each job requires a successful predecessor. Training also requires a verified smoke adapter update. A failed stage blocks its successors. No jobs depend on the laptop, an open VPN session or a running local shell.

| Job | Stage | Work | Maximum H200 hours |
|---|---|---|---:|
| 212070 | F6A | 07 smoke and mixed-reward check | 1 |
| 212071 | F2 | 07 control from base | 10 |
| 212072 | F6B | 08 rank reward smoke | 1 |
| 212073 | F3 | 08 rank reward from base | 10 |
| 212074 | F4 | 09 paired development evaluation | 6 |

The new jobs reserve at most 28 H200 hours. Including 7.5 hours reserved for earlier work gives 35.5 of the 50-hour 4B budget. Slurm's accounting service refused connections at launch. The ledger retains complete reservations pending reconciliation. The live scheduler records job state and runtime separately. The prior ledger and return manifest are preserved in the private e3 folder.

The initial seed-0 control smoke generated 16 correct answers. With identical rewards within each group it produced zero active responses, as expected. The predeclared seed-6 smoke uses a separate output directory to test a mixed group. The sandbox passed 24/24 sample programs with each of one and two workers. Smoke settings never carry over optimizer state or adapters to the full runs.

## What changes between runs

Both jobs use the pinned Qwen3-4B snapshot on a single H200, a 0.70 engine memory share, 256 maximum sequences, 40,960 context and 32,768 generated tokens. Both start from base with seed 0. The order draws 800 of the 802 training questions without replacement. Each run uses 50 steps of 16 groups × 8 responses, for 6,400 graded answers. The LoRA optimizer uses AdamW with learning rate 0.00001, clipping at 1.0, group mean centering and normalization by active completion tokens.

- [07](../../07-rl-control.md) gives correct answers 1, finished unreadable failures −1 and other failures −0.5. Its length multiplier is zero.
- [08](../../08-efficiency-rl.md) adds up to 0.05 based on total generated length when at least four correct, finished, readable replies have a single close, no extra opening tag and varying lengths. The shortest eligible reply gets rank 1 and the longest 0, averaging ties.
- The [trainer](../../rl_train.py) checks zero-multiplier reward and advantage equality on every batch and records per-response eligibility, grade, length, rank, bonus and advantage. [Unit tests](../../test_rl.py) exercise ties, excluded responses and gradients. A separate [temporary-data test](../../test_rl_loop.py) verifies both 50-step logs and the comparison export. These tests are separate from measured model performance.

## Evaluation and handoff

The [evaluation job](../../rl_score.sh) scores the two step-50 adapters first, then pairs at steps 20, 30 and 40. It checks projected duration after each pair. The existing private encrypted relay transfers all eight adapters, logs and completed results to the RTX. The RTX processes any remaining pairs and consolidates the results. The signed transfer window ends 21 December 2026 at 17:24 UTC. Both machines need to stay available through the handoff.

Paths below are relative to the campaign checkout on the indicated machine.

| Record | Location |
|---|---|
| Protocol and checksums | `runs/stop_v3/e3/` on Perun |
| Accounting and job logs | `runs/stop_v3/ledger.json` and `runs/stop_v3/logs/slurm-<job>.out` on Perun |
| Per-step training records | `checkpoints/stop_v3/e3a/log.jsonl` and `checkpoints/stop_v3/e3b/log.jsonl` |
| Training comparison | `runs/stop_v3/e3_comparison.csv` |
| Per-checkpoint reports | `runs/stop_v3/dev/e3{a,b}_step{20,30,40,50}.md` |
| Paired endpoint and full curve | `runs/stop_v3/e3/endpoint50-contrasts.csv` and `runs/stop_v3/e3/curve.csv` on RTX |
| Completion and review | `runs/stop_v3/e3/all.ok` and `runs/stop_v3/e3/RESULTS.md` on RTX |

The paired step-50 endpoint is reported independently from the checkpoint ranking. The development screen requires at least 10% paid savings, overall accuracy change of at least −1 pp and at least −3 pp in every eligible group. Check judge logs and hardware differences before locking a recipe. No confirmation, replication or scaling job is in this queue.

## Launch verification · 17 December, CET

The control smoke completed successfully at 09:26:40 after 11m 37s on one H200. The seed-6 check produced one correct and 15 incorrect responses, eight active responses and a verified nonzero adapter update. There were no capped or unreadable answers in either smoke run. Peak sampled GPU usage was 129,677 MiB. Smoke results are implementation checks only.

Slurm started the full control at 09:26:40. Its sandbox passed both worker configurations and all three reward tests passed again in the allocation. The rank reward job and the development sweep remain dependent on successful earlier stages. A live encrypted transfer and cleanup probe passed between Perun and the RTX. No full RL results were available at launch.
