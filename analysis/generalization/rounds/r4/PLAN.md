# Round r4: written before the run (2026-12-23, 02:35 UTC)

127 questions of at least 8k base thinking tokens, none used in r1-r3 or in training (77 dev/val, 50 selection). One
draw per arm, compared with stored base draws. Same generation settings as before, seed 64000.

Arms: v1_direct, v1_direct+soft2, distilled v1_a2/step50 at x0.625, x1, x1.5.

What decides:
- Tokens: a trained arm must save at least 5 points more than v1_direct, interval of the paired difference above zero.
- Accuracy: point estimate at most 2 points below base AND not below v1_direct by more than 2. With 127 questions the
  interval is about +-7 points, so passing means "no sign of a loss", not "proved equal".
- The strength is chosen here, on r4 alone. r1-r3 questions are not pooled in for that choice.

If every trained arm loses more than 2 points and v1_direct+soft2 does not: training as it stands is not worth it, the
no-training combination is the result so far, and the next training run needs a correctness signal.
If a trained arm passes: train on replies under 8k only and test above 8k (stage 1b), the actual generalisation test.
