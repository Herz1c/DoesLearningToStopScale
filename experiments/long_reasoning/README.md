# Long reasoning experiments · RTX and Perun schedule

**Start with [00 · Setup](00-setup.md), then run [01 · E0](01-reader.md) on the RTX.** After the reader check, start two independent sequences. Keep the RTX PRO 6000 96 GB busy with supervised experiments while one Perun H200 141 GB handles long generation and online RL.

**Budget: 50 H200 GPU-hours for 4B and 150 for 27B, 200 maximum.** Track reservations and actual charges in the [shared ledger](12-perun.md#budget-ledger) from the first Perun job. Only 27B requires the [replication gate](10-replication.md). The RTX has no allocation limit.

## Run order

Read across each row. Within a column, finish one job before starting the next. The two columns can advance at different speeds. Wait for both at selection. The numbers identify files, so you can keep your place even when 07 starts before 06 finishes.

| Phase | RTX PRO 6000 | Perun H200 | Move on when |
|---|---|---|---|
| 1 · Prepare | [00 · Setup](00-setup.md) and [01 · Reader](01-reader.md) · 2–4 h plus setup | Stage files on CPU. No GPU reservation yet | Inputs frozen, judge works, reader policy saved |
| 2 · Run in parallel | [03 · Control](03-trace-control.md) → [04 · Close weight](04-close-weight.md) → [05 · Labels](05-conservative-labels.md) → [06 · Combined](06-combined.md) · 16–24 h including shared work | [02 · Controller](02-controller.md) · 4–7 h → [07 · RL control](07-rl-control.md) · 8–10 h → [08 · Efficiency RL](08-efficiency-rl.md) · 8–10 h | Each planned arm has a complete dev evaluation or a documented failure |
| 3 · Compare | [09 · Score](09-selection.md) the four supervised arms as they finish. Consolidate the results here | Score the controller within 02. Use [09](09-selection.md) for all eight RL checkpoints · 4–6 h total | Lock one qualifying recipe before opening confirmation |
| 4 · Replicate | [10 · Held-out lengths](10-replication.md) for a supervised, static or controller winner. Run final confirmation here for every winner | Only for an RL winner, retrain on restricted lengths · 4–10 h | Both original and restricted recipes pass on untouched confirmation |
| 5 · Scale | [11 · Agent pilot](11-agent.md) · optional 14–32 h | [12 · 27B](12-perun.md) · up to 150 GPU-h after both passes | Report each track separately |

**Default to the full study.** If the goal is a faster first decision, predeclare a first pass with 02–06 only. Add the RL pair on development data if needed before locking a finalist. If E0 cannot produce a reliable reader, pause the controller, record why and continue the independent supervised control and RL work. Never interpret a missing arm as a negative result.

## How to spend the hours

- The full 4B plan uses **24–33 H200 hours before replication** and **28–43 with RL replication**. The remaining 7 hours of the 50-hour allocation cover smoke tests, retries and overruns. Unused hours stay unspent. Use the RTX if a projected charge would exceed 50.
- Historical long generation measured about 3.4M tokens/hour on the RTX and 9.4–10.0M on the H200 on different workloads. Re-estimate after the first 10%. Allow extra time for the queue, implementation, file transfer, CPU grading and repeats. The shared dev evaluation is counted once. Parallel elapsed time depends on the slower sequence.
- Run commands from the **repository root**. “Build” marks missing functionality. Archive checks, original SFT and the zero-bonus RL control use existing code. Build the branch logger, controller, alternative loss, label filter, rank reward and agent router before booking their runs. These instructions do not submit jobs.
- Keep the [historical registration](../../PREREGISTRATION.md) and [audit](../../analysis/long_audit/REPORT.md) intact. The following rules are proposals for a new study.

## Shared rules for every 4B run

- Use the environment in 00. Log model and tokenizer revision, code commit and local diff, dataset hashes, effective arguments, sampling, seed, device, timing, peak memory and judge version. Use separate output folders. Resume only if the manifest matches. A change to data, seed, reward, weights or prompt needs a new run ID.
- Qwen3-4B, temperature 1, top-p 0.95, top-k 20, min-p 0, cap 32,768 generated tokens. Respect 40,960 context including prompt and delimiters. Use the same prompt and sampler across arms unless the experiment explicitly varies them. Count unfinished generations as wrong. Use the sandboxed judge after GPU generation for code.
- **Split by question family.** Never use a public reference test to train, tune a threshold or choose an adapter. Use the old calibration training subset for E2/E3, fresh E0/E1 questions for reader and controller development, a common new development split for selection and a locked new confirmation split. Previously seen results are diagnostics. Freeze splits, thresholds, tie rules, planned arms and success criteria in a dated protocol before generating new outputs.
- **Selection metric.** Accuracy is strict and finished. Compute equal-domain mean accuracy change in percentage points, per-domain and length-bucket changes, and pooled total saving = 1 − candidate paid tokens / base paid tokens at equal question and sample counts. Count all thinking, answers, retries, probes and abandoned branches used by the deployed policy once. Report training data collection separately. Also report macro thinking saved, caps, repeated closing tags, right-to-wrong and wrong-to-right transitions, and p50/p95 latency. Bootstrap whole questions within domain 10,000 times. Time and input-token costs are separate.
- **Proposed screen.** Require ≥−1 pp overall, ≥−3 pp in each eligible length bucket and each domain, and ≥10% pooled total savings. The domain and cost requirements are additions to the old screen. Use base mean thinking buckets below 2k, 2–8k, 8–32k and ≥32k with the repository's small-bucket merging. Require at least 20 distinct questions with base mean ≥8k before claiming long performance. Report uncertainty. A point pass alone does not demonstrate noninferiority.
- **After every step**, save the result card below under the stage directory, including failures. Archive only aggregates in version control. Preserve local raw records for replay. If an implementation check fails, repair it and rerun that arm before drawing conclusions.

### Result card

| Field | Record |
|---|---|
| Stage, run ID, commit, seed, data hash | |
| GPU model × allocated hours, wall time, peak memory | |
| Questions × samples, missing/duplicate rows, judge errors | |
| Strict accuracy and change with 95% interval | |
| Per-domain and bucket changes, ≥8k count | |
| Thinking, answer, probe and total tokens, savings, p95 | |
| Cap rate, duplicate closes, losses, rescues | |
| Artifact paths, deviations, verdict, next step | |
