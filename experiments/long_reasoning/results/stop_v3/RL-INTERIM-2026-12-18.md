# RL development results · 18 December 2026, 22:32 CET

Both training runs finished 50 steps. Six of eight checkpoints have complete development scores. **None met the 10% paid-token savings requirement.** The next two scores are for 08 at steps 30 and 40. Confirmation remains sealed.

Each checkpoint answered the same 200 questions four times on the KInIT RTX PRO 6000. The base scored 605/800 (75.625%) and used 4,244,311 paid tokens. Positive usage changes below mean more tokens spent. The linked reports show savings with the opposite sign, group results and paired intervals.

| Experiment | Step | Strict correct | Accuracy change (pp) | Paid token usage change |
|---|---:|---:|---:|---:|
| 07 control | [20](e3a_step20.md) | 615/800 | +1.250 | +2.47% |
| 07 control | [30](e3a_step30.md) | 614/800 | +1.125 | +3.31% |
| 07 control | [40](e3a_step40.md) | 609/800 | +0.500 | +0.99% |
| 07 control | [50](e3a_step50.md) | 616/800 | +1.375 | +3.46% |
| 08 efficiency | [20](e3b_step20.md) | 620/800 | +1.875 | +2.39% |
| 08 efficiency | [50](e3b_step50.md) | 610/800 | +0.625 | +1.94% |

At step 50, 08 spent fewer tokens than 07 but got six fewer answers correct. Both exceeded the base cost. The highest observed accuracy so far was 77.5% for 08 at step 20. Its paired 95% interval for the accuracy change spans 0 to +3.75 percentage points. These are exploratory development comparisons.

## Training and recovery

The [training comparison](e3_comparison.csv) covers 6,400 samples per run. The efficiency bonus distinguished correct answers in 595/800 training groups. Training accuracy was 72.55% for 07 and 72.06% for 08.

After the [step 18 interruption](RL-RECOVERY-2026-12-18.md), the replacement Perun worker completed steps 19–35. Slurm recorded job 212426 as failed, but the worker delivered the verified step 35 checkpoint. The RTX completed steps 36–50 at 19:31 CET. The recovered training manifest passed on the RTX and all six development manifests passed on the RTX and locally.

The original checkpoint lacked random generator state, so step 19 resumed the adapter and AdamW with a fresh dropout seed of 180019. The recovered log differs from the original first 18 records in one field. Later updates changed the saved step 18 hard target from 31,744 to 32,768 because the resume code reused the same dictionary. Step 19 records the original 31,744. These target diagnostics do not enter generation or reward calculation. Both logs are retained separately.
