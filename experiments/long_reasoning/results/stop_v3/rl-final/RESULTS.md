# RL development results

The paired endpoint is B minus A at step 50. The table includes every planned checkpoint.

| Arm | GPU | Correct / 800 | Change (pp) | Paid saved | Worst group (pp) | Pass |
|---|---|---:|---:|---:|---:|---|
| e3a_step50 | RTX | 616 | +1.375 | -3.46% | -1.250 | False |
| e3b_step50 | RTX | 610 | +0.625 | -1.94% | -4.375 | False |
| e3a_step20 | RTX | 615 | +1.250 | -2.47% | -1.875 | False |
| e3b_step20 | RTX | 620 | +1.875 | -2.39% | +0.000 | False |
| e3a_step30 | RTX | 614 | +1.125 | -3.31% | -1.875 | False |
| e3b_step30 | RTX | 611 | +0.750 | -4.61% | -0.595 | False |
| e3a_step40 | RTX | 609 | +0.500 | -0.99% | -3.750 | False |
| e3b_step40 | RTX | 626 | +2.625 | -0.05% | -1.250 | False |

Paired step 50 changes with 95% intervals

- accuracy_pct -0.75 pp [-2.625, 1.125]
- saved_pct 1.518126 pp [-1.682379, 4.473434]

No RL checkpoint qualified.
Review grading, timing and any cross-device comparisons before locking a finalist. Confirmation remains sealed.
