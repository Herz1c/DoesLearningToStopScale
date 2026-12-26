# Qwen3-4B · experiments 01–06

**Complete on 17 December 2026. No candidate met the development criteria.** The RTX queue finished at 04:32 CET. The last report finished at 04:33. All results below use the same 200 development questions with four draws each. Confirmation remained sealed. No reinforcement learning or scale-up runs were launched.

[01 · The reader](REPORT.md) passed the natural-end pilot. [02 and 04](UPDATE-1633.md) and [05](UPDATE-2026-12-16.md) describe the earlier runs and interrupted GPU handoff. The recovered queue completed 06 and all four follow-up runs without further interruption.

| Run | Correct / 800 | Change vs base, pp | Paid tokens saved | Result |
|---|---:|---:|---:|---|
| Base | 605 | — | — | Reference |
| [02 · Controller](e1.md) | 610 | +0.625 | −0.28% | Missed savings |
| [03 · Trace control](development.md) | 610 | +0.625 | 7.48% | Missed savings and medium-length accuracy |
| [04 · Equal close weights](e2b.md) | 512 | −11.625 | 69.54% | Missed accuracy |
| [05 · Conservative labels](e2c.md) | 602 | −0.375 | 4.67% | Missed savings and medium-length accuracy |
| [06 · Combined](e2d.md) | 547 | −7.250 | 65.94% | Missed accuracy |

The screen requires at least 10% fewer paid tokens, no more than 1 percentage point of overall accuracy loss, and no more than 3 points of loss in each domain and eligible length group. Intervals below use 10,000 paired question resamples within domain. They describe development uncertainty for these trained models. They do not measure variation across training seeds.

## 06 · Combining the changes

The combined model used 1,445,631 paid tokens versus 4,244,311 for base. Savings were 65.94% (95% interval 61.10–70.24%). Accuracy was 68.375% versus 75.625%, down 7.25 pp (95% interval −10.625 to −4.000). It lost 98 previously correct answers and rescued 40. Accuracy fell 20.625 pp in code, 12.50 pp in math, and 18.33 pp on the 45 questions averaging at least 8k thinking tokens at base.

The first close occurred before 2k tokens on 747 of 800 responses, versus 447 for base. Only two responses reached 8k before closing. The model spent 486,064 tokens through the first close and 959,567 afterward. There were 92 responses with repeated closing tags and one unfinished response. [Counts and percentiles](e2d.csv) · [Paired intervals](e2d-contrasts.csv) · [First closes](e2d-hazards.csv)

## Matched comparison

The original controls included two rows without valid conservative replacements. The matched runs use identical ordered keys across 1,018 examples and 128 optimizer steps each. A and B share one file hash, C and D another. Comparing 06 to the matched equal-weight control gives a 0.625 pp gain. The 95% interval includes zero. Conservative labels did not reliably recover the accuracy lost with equal weighting.

| Comparison | Accuracy change, pp [95% interval] | Change in savings, pp [95% interval] |
|---|---:|---:|
| [B](e2b_matched.md) − [A](e2a_matched.md) · equal weights on original labels | −6.00 [−9.13, −2.88] | +60.47 [+54.45, +66.36] |
| D − C · equal weights on conservative labels | −6.875 [−9.63, −4.25] | +61.27 [+55.75, +66.62] |
| C − A · conservative labels at ordinary weights | +1.50 [−0.63, +3.75] | −4.92 [−9.18, −0.72] |
| D − B · conservative labels at equal weights | +0.625 [−1.75, +3.00] | −4.12 [−7.54, −1.08] |
| D − C − B + A · interaction | −0.875 [−4.13, +2.38] | +0.80 [−4.46, +5.91] |

[Matched runs](factorial.csv) · [All contrasts](factorial-contrasts.csv) · [First closes](factorial-hazards.csv)

## Updated reader

Both label rules used the same 2,624 newly graded draws at 656 cuts. The comparison kept 501 early targets under the conservative rule, used 155 full fallbacks, kept 207 whole rows and used natural completions for 153 unsupported cuts. Four rows were excluded. Both models completed 127 steps on 1,016 matched rows.

The [original rule](e2a_fresh.md) scored 594/800 and saved 2.60%. The [conservative rule](e2c_fresh.md) scored 608/800 and used 0.38% more tokens than base. The paired improvement was 1.75 pp [−0.25, +3.75] with a −2.98 pp change in savings [−7.46, +1.44]. Neither run qualified.

[Fresh runs](sensitivity.csv) · [Contrasts](sensitivity-contrasts.csv) · [First closes](sensitivity-hazards.csv)

## Execution checks

All ten development datasets including base had 800 responses. Input, checkpoint and output checksums passed on the RTX. Local recomputation reproduced the matched and updated-reader CSVs byte for byte. [Environment and method](RUNS.md) · [Aggregate checksums](final-01-06.sha256)

| RTX run | Start to finish, CET | Sampled peak MiB | Code timeouts or missing verdicts on first pass |
|---|---|---:|---:|
| 06 | 16 Dec 16:59–18:46 | 89,267 | 2/160 |
| Matched A | 16 Dec 18:46–21:21 | 89,267 | 4/157 |
| Matched B | 16 Dec 21:21–22:56 | 89,301 | 2/159 |
| Fresh A | 16 Dec 23:14–17 Dec 01:49 | 89,703 | 2/157 |
| Fresh C | 17 Dec 01:49–04:32 | 89,301 | 2/155 |

The fresh label judge also flagged 3/737 code programs. None of the flagged programs passed a solo retry. The per-request latency distribution was unavailable. The older execution notes are dated snapshots. This report supersedes their queue status.
