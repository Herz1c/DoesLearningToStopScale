# Short chains, long tests: results of all stages

Run on 31 December 2026 (tests and smoke run from the evening of 30 December) at commit `c891cbe`, unchanged, on H200 cards. The plan and the rules are in `SHORT_CHAINS.md`.
These are copies of the files the study wrote into `runs/short`. Replies and checkpoints are not here.

**Verdict of the written rule (`first.md`): B and E go on.** A passes every condition as well, with a smaller lead; at most two arms may go on.
C, C2 and D save less than 10% of the tokens on long questions. F fails: 46% of its replies run into the limit of 100,000 tokens.

**With the presence penalty of 1.5 (`penalty.md`, 1 January 2027, commit `6bca278`): B and E both hold**, by both counts. On the 192 long questions, against the base with the
penalty, B saves 13.6% [10.5, 16.7] at +0.7 points [-1.1, +2.6] and E 26.1% [23.1, 29.1] at -0.2 [-2.0, +1.6].

**Against a fixed limit, both with the penalty (`limit.md`, 1 January 2027, commit `7eb7bd5`): E is better**, +2.8 points [+0.3, +5.5] at the same number of tokens on the 192 long questions.

**E again (`again.md`, 1 January 2027, commit `7eb7bd5`): yes, on to a larger model.** 530 new questions, three training seeds, all seeds together against the base with the penalty:

- Long questions (224): repeats. Saves 26% [24, 28] at -0.4 points [-1.7, +0.9]; by seed 24%, 26% and 28%.
- Against a fixed limit, long questions: better, +5.1 points [+2.6, +7.6]; long mathematics alone +5.0 [+2.7, +7.5].
- Programs (120, never trained on): holds. Saves 28% [24, 31] at +6.7 points [+4.0, +9.4].
- Easy questions (150): holds. Saves 41% [37, 46] at +0.1 points [-0.7, +0.8].

## Files

- `measure.md`, `settings.json`, `check.json`, `check.gradient.json`, `speed.jsonl`, `dev.tags.json`: stage `measure`
- `bank.md`, `bank.json`, `form.json`, `first.md`, `first.json`: stage `first`
- `measure/`, `bank/`, `first/`, `penalty/`: all grades, one line a reply; `first/cap.jsonl`: the base's replies cut at the fixed limits
- `penalty.md`, `penalty.json`: stage `penalty`
- `limit.md`, `limit.json`, `penalty/*.limit.jsonl`: stage `limit`
- `again.md`, `again.json`, `again/`, `pool/again.jsonl` (the questions): stage `again`
- `logs/`: training logs and the draw of the new questions. The only change to any file: one path a training log, replaced by `<ENV>`.
- `extra/`: a look of our own, made after the results were seen. It is **not** part of the study's rule.

## Read with care

- **`correct` on multiple choice is largely format.** It refuses a reply that writes its last line "Final answer: X" twice. The base does that in 210 of 800 replies. Against the base, A, B and E gain
  25 to 28 points of `correct` there, and between -1.5 and +0.8 points of `knows`, which ignores the format.
- **The lead over a fixed limit comes from the 10 multiple-choice questions among the 192 long ones.** On the 182 long mathematics questions it is +0.7 [-1.4, +2.8] points for B and +0.1 [-2.5, +3.1]
  for E, that is, not shown (`extra/lead_check.txt`; the first line repeats the numbers of `first.md`).
- **With the penalty** that lead is there on long mathematics too: +3.7 [+1.2, +6.5] for B and +4.6 [+1.5, +7.7] for E, and +2.2 [-0.1, +4.6] for the base with the penalty alone
  (`extra/lead_penalty.txt`). But the fixed limits were only measured on replies without the penalty, so this is not a like-for-like comparison.
- The first round, `penalty` and `limit` are one seed, on the questions E was picked on. `again` has new questions and two more seeds.
- **The gain on programs is mostly about finishing, not about better programs.** 6.2% of the base's replies contain no program, against 2.2% of E's. Of the replies with a program, 62.3% and 64.8% are right.
  The rule also refuses a reply with a second `</think>`; without that the gain is +4.9 points instead of +6.7 (`extra/programs_again.txt`).
- On the 29 questions of 32,000 to 100,000 tokens E is at -2.9 points [-6.8, +0.6]: too few questions to tell.

## Card hours

All stages: 48.9 hours of work, by the study's own ledger; `limit` 0.4, `again` 10.6, `penalty` 3.9. The first round: `measure` 3.5 and `first` 30.6 hours of work, by the study's own ledger. Cards held by all its jobs, tries and smoke runs included: about 43 (one of the two cards had nothing to do for the last 8.5 hours of `first`).
