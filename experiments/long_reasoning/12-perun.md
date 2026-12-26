# 12 · Perun H200 · Conditional 27B scaling

[Run order](README.md) · **Hard ceiling of 200 H200 GPU-hours across the campaign**

**Use this ledger from day one.** The 4B jobs can start after [setup and handoff](00-setup.md). The gate below applies only to P2–P8.

**27B entry** — require both passes in [10](10-replication.md). Save a new dated 27B protocol with locked methods, training data, thresholds, seed counts, estimands, permitted evaluation openings and stop rules. Do not change the [earlier registration](../../PREREGISTRATION.md). The optional agent pilot does not unlock 27B.

## Budget ledger

These limits include setup inside GPU allocations. Deduct any hours already charged to this campaign. Keep one authoritative copy of the ledger. Record the job ID, requested GPU-hours, actual GPU-hours and reason for every retry. Unused 4B time does not expand the 27B envelope.

| ID | Work | Maximum GPU-h | Reserved | Actual | Slurm IDs |
|---|---|---:|---|---|---|
| F1 | [02 · Controller](02-controller.md) including dev | 7 | | | |
| F2 | [07 · RL control](07-rl-control.md) | 10 | | | |
| F3 | [08 · Rank reward](08-efficiency-rl.md) | 10 | | | |
| F4 | [09 · Eight RL checkpoint evaluations](09-selection.md) | 6 | | | |
| F5 | [10 · Restricted RL retraining](10-replication.md) if needed | 10 | | | |
| F6 | 4B smoke tests, retries and extra work | 7 | | | |
| | **4B subtotal** | **50** | | | |
| P2 | 27B smoke and training data | 25 | | | |
| P3 | First locked method | 20 | | | |
| P4 | Second predeclared method or replication | 20 | | | |
| P5 | Validation and ablations | 15 | | | |
| P6 | Locked reference evaluation | 30 | | | |
| P7 | Same-harness ThinkingCap comparison | 20 | | | |
| P8 | 27B contingency | 20 | | | |
| | **27B subtotal** | **150** | | | |
| | **Campaign maximum** | **200** | | | |

For each job, reserve allocated GPU count × requested wall hours, including every array element. Two H200s for 10 h consume 20 GPU-h. Include pending and running jobs at their full reservations. Replace completed reservations with actual charged time. Count a parent allocation once. Avoid double-counting job steps. Do not submit a job whose worst-case charge exceeds the stage or remaining total.

```bash
squeue --user="$USER" --format="%.18i %.24j %.10T %.10M %.10l %.20b"
# After a run, set JOB_ID to the numeric allocation ID.
sacct -X -j "${JOB_ID:?set JOB_ID}" --format=JobID,State,ElapsedRaw,AllocTRES%80
```

## 27B sequence after the gate

- [ ] **P2.** Verify account, partition, actual H200 count, cache, storage and sandbox inside the allocation. Pin Qwen3.8-27B. Recheck prompt construction because this tokenizer opens thinking in the prompt. Resolve the closing token dynamically. Recheck E0 at 27B on development data. Smoke-test memory and one short and one long prompt. Measure tokens/h on the first tenth of the workload. Reuse valid calibration data only if model revision, data hashes, reader and grades match. Keep corrected code grades separate from older records.
- [ ] **P3.** Transfer the selected method, fitting new 27B probes or adapters from the 27B base. Do not copy 4B weights. Follow [long_27b.sh](../../chains/long_27b.sh) for environment and judge conventions. The historical chain implements old objectives. Build a stage-specific job script with fresh output directories and explicit GPU/time limits before submission. For a controller, budget fitting and inference integration here.
- [ ] **P4.** Run only a predeclared alternative or independent seed. Skip if no second arm was planned. Do not spend on post-test tuning.
- [ ] **P5.** Evaluate on disjoint validation questions before opening reference sets. Keep 65,536 generation cap for comparability with the prior 27B pilot. Require the registered ≥−1 pp overall and ≥−3 pp per eligible bucket plus the additional paid-cost and domain screens. If no qualifier, stop. Save one finalist and its immutable manifest.
- [ ] **P6.** Lock seven reference sets, prompts, sampling, grading and limits. Use [reference evaluation](../../evaluation/reference.py) for the historical comparison, with matched base and candidate records. Ensure GPQA has both arms and LiveCodeBench is fully regraded. Check the short benchmarks twice, separate capped and higher-cap stress tests, and record timeouts. The old 27B targets were ≥30% mean thinking reduction, ≥−1.5 pp average, ≥−4 pp per set, ≥40% short savings at ≥−1.5 pp, ≥−2 pp per length bucket and no increase in replies under 20 thinking tokens. Report every criterion. If the budget cannot cover the full protocol, report incomplete coverage.
- [ ] **P7.** If the comparison weights and data are accessible, run the base, locked method and ThinkingCap at identical effort in one harness. Check the [benchmark harness](../../tc_bench/README.md) for differing prompt and seed conventions. Reuse base outputs only on exact matches. Start with a costed subset fixed in advance. Do not submit the whole suite blindly. Keep agent episodes separate.
- [ ] **P8.** Use only for documented failures or a documented reallocation within the 150-hour 27B ceiling. Save the final ledger, manifests, per-set tables, paired uncertainty, deviations and raw run locations. Archive results without shipping private prompts or credentials.

**Finish** — report success, partial coverage or failure against the locked protocol. Preserve the 4B result even if scaling fails.
