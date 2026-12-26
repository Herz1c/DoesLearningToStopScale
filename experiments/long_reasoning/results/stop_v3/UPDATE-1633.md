# Controller and equal-weight results · 15 December 2026, 16:33 CET

**Neither new result clears the development screen.** All arms use the same 200 questions and four draws per question. Each improvement or loss is relative to the shared base. Brackets give 95% paired bootstrap intervals from 10,000 question resamples within domain.

| Arm | Strict accuracy | Change in percentage points | Paid tokens | Paid savings |
|---|---:|---:|---:|---:|
| Base | 605/800 (75.625%) | — | 4,244,311 | — |
| [02 · Controller](e1.md) | 610/800 (76.25%) | +0.625 [−1.13, +2.38] | 4,256,031 | −0.28% [−3.30, +2.57] |
| [03 · Trace control](REPORT.md) | 610/800 (76.25%) | +0.625 [−1.75, +3.00] | 3,926,911 | 7.48% [3.07, 12.11] |
| [04 · Equal close weights](e2b.md) | 512/800 (64.00%) | −11.625 [−14.88, −8.50] | 1,293,020 | 69.54% [65.75, 73.31] |

## 02 · The controller rarely exited

Perun job 209721 returned verified outputs to the RTX at 16:30:20 CET. Calibration selected the elapsed-time policy with a 0.5% risk threshold and one qualifying check. It had one calibration exit and two internal-check exits. On development, 18 of 480 supported responses took forced exits, all in code. The other 320 constraint and tool responses reused base outputs. No extra probe tokens were charged.

There were 30 rescues and 25 losses. The policy met the accuracy floors but spent 11,720 more tokens than base, missing the 10% savings requirement. The repository validator checks a narrower accuracy rule, which explains the pass in its log. Cross-hardware generation and sampling differences limit attribution of small accuracy changes to the exits. Three of 159 development programs timed out or lacked a verdict on first pass. None passed the solo retry.

## 04 · Equal weighting led to much earlier closes

Training finished at 14:43:39 CET after 128 steps. Development finished at 15:10:12. The first close occurred before 2,000 tokens in 771/800 responses, versus 447 for base and 519 for the trace control. No first close reached 8,000 tokens. Repeated closing tags occurred in 91 responses, versus zero for base and two for the trace control. Post-close output rose from 269,385 tokens at base to 938,777. Four of 155 programs timed out or lacked a verdict on first pass. None passed the solo retry.

Code accuracy fell 26.875 points relative to base, math 22.50 points and the long group 25.56 points. The run lost 121 previously correct responses and rescued 28. Compared directly with the original trace control on identical training rows, the change was −12.25 points [−15.25, −9.25]. The two-row exclusions for the later matched comparison do not affect this pair.

[Original pair](original-pair.csv) · [Paired contrasts](original-pair-contrasts.csv) · [Closing frequencies](original-pair-hazards.csv) · [Earlier report](REPORT.md)

05 started training at 15:10:21 CET. Its development outcome and the combined arm in 06 remain pending at this snapshot. No confirmation results were used.
