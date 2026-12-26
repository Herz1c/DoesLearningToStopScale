# Entropy diagnostic (Qwen3-4B)

A visual tool for asking whether the model's per-token uncertainty says anything about *where in the thinking the
answer is already settled*, the point the paragraph-by-paragraph forced answers measure. It is diagnostic only:
nothing is trained, and no number from it decides anything registered in `PREREGISTRATION.md`.

## What is computed (on Perun, `entropy_viz/run.sh`, one H200)

| Step | What | Output |
| --- | --- | --- |
| `build_data.py` | 20 GSM8K test + 20 MATH-500 (4 per level) + 20 GPQA-Diamond, long-track prompts | `data/entropy_4b.jsonl` |
| rollouts | `stopping/long_rollouts.py`, 2 per question, 32k cap, vendor sampling (T=1, top-p 0.95, top-k 20), for **base**, **grpo** (`checkpoints/4b/grpo`, the short-task adapter) and **pilot_trace** (`checkpoints/4b_long/pilot_trace`) | `runs/entropy_4b/<model>/` |
| `forced.py` | at every paragraph boundary of the thinking (at most 80 per rollout, evenly spread beyond that), close `</think>` and sample 2 answers; same boundaries and closing as `stopping/find_stop_points.py` | `runs/entropy_4b/forced/T__S.jsonl` |
| `score.py` | teacher-forced pass: per generated token, the entropy and varentropy of the scorer's full next-token distribution (temperature 1, no truncation), the surprisal −log₂ p and rank of the token actually written, and the top 5 | `runs/entropy_4b/scores/T__S.jsonl` |
| `export.py` | viewer data | `entropy_viz/viewer/data/` |

Five (trace, scorer) pairs: every model on its own rollouts, plus the **base model's rollouts scored by each
adapter** (`base:grpo`, `base:pilot_trace`), so base and adapters can be compared token by token on the same
text. Forced answers in a cross pair are the adapter's answers when cut inside the base model's thinking.

Units are bits throughout. "Right" at a boundary means both forced answers are right (`knows`,
`stopping/grading.py`). The **settled point** is the earliest boundary from which every later one is right
(`stopping/readouts.py: settled`); it exists only when the last boundary is right.

## Running

```bash
# on Perun, from the project base (copies of the adapters are in repo/checkpoints/4b_entropy/)
sbatch entropy4b.sbatch          # smoke test on 2 questions first, then the full run; ~2-3 h
# back on the laptop
scp "perun:$PERUN_BASE/repo/entropy_4b_viewer.tar.gz" .
tar xzf entropy_4b_viewer.tar.gz            # unpacks entropy_viz/viewer/data/
xdg-open entropy_viz/viewer/index.html     # works from file://, no server
```

## The viewer

**Trace tab.** Pick a trace on the left (✓/✗ = the reply's grade, number = thinking tokens, ⚠ = hit the cap).

- Chart, top: the per-token metric (entropy / surprisal / varentropy / rank) as a moving average (slider),
  one line per scorer; *Δ vs base* plots adapter minus base on the same tokens. Above it, one strip per scorer
  with the forced answer at each paragraph boundary (● ✓ right twice, ◐ once, ● ✗ wrong) and ▼ the settled point.
- Chart, bottom: the mean of the metric per paragraph.
- Drag across the chart to select a range, click to jump the text there, *Zoom to selection* for long traces.
- Text: every token is coloured by the chosen scorer's metric. Hover a token for its entropy, surprisal, rank
  and top 5 alternatives. Each paragraph starts with a ¶ badge: its mean and the forced answer at its end
  (hover for the answer text). Click the badge to select the paragraph.
- **Selection** (drag, text selection or a ¶ badge): per scorer, mean / median / max entropy, the share of
  tokens above 1 bit, mean and total surprisal, mean varentropy, and the ratio to the trace's thinking mean.

**Aggregate tab.** From the per-paragraph summaries of all traces in the ticked sets:

- paragraph mean around the settled point (offset −15…+15 paragraphs): does uncertainty change once the
  answer is settled?
- paragraph mean by the forced answer at its end (right twice / once / wrong);
- paragraph mean along the thinking (10 position bins), to separate "late in the trace" from "after settling".

*Lines by* switches between sets (one trace:scorer pair) and scorers (base traces scored by base / grpo /
pilot, sets pooled). *Relative* divides each paragraph by its trace's mean, which removes differences between
questions in overall entropy.

## Caveats

- 60 questions × 2 rollouts is enough to look at, not to conclude. The aggregate charts show n in their tooltips.
- With more than 80 boundaries in a rollout, forced answers are spread, so the settled point is found late.
- A boundary at the rollout's own end ends in one newline, every other boundary in two (as in the stop search).
- The entropy is that of the unmodified distribution; the rollouts were sampled with top-k 20 / top-p 0.95.
