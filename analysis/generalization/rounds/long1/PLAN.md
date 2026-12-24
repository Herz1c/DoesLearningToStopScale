# long1 + long2: does gate2_close lose accuracy on long questions?

Written 23 December 2026, before any reply of these rounds exists.

**Why.** On the 167 held-out questions with at least 8,000 thinking tokens, all three draws give gate2_close -2.6 points
against the base, 95% interval -7.2 to +1.8. The limit is -2. That is too wide to say whether anything is lost.

**Questions.** Mathematics and programs only (no other task reaches this length). 480 that no experiment has used, plus the
240 of the earlier sets e0 and e1. gate2_close was neither trained nor chosen on any of them. The sealed confirmation set
stays closed.

**Long** = one base draw (the choosing draw) has at least 8,000 thinking tokens. That draw is not used for anything else.
For e0 and e1 it is stored draw 0, which gives 142 long questions; for the 480 it is made now. About 250 are expected.

**Draws.** Three of the base and three of the model per long question, same engine, same settings, limit 32,768 tokens.
e0 and e1 have one of the three base draws stored (draw 1). Nearly all the variance is between draws of the same question
(0.11 and 0.09 per draw, about 0.00 between questions), so 400 questions should give about +-2.5 points.

**Main number.** Mean over the new long questions of (share right, model) - (share right, base); bootstrap over questions.
An answer inside unfinished thinking counts as wrong on both sides.

**Rule**, applied once, when both rounds are complete:
- LOSES ACCURACY if the whole interval is below 0.
- HOLDS if at most 2 points are lost and the interval excludes a loss of 5 or more.
- OPEN otherwise. No draws are added afterwards to change the outcome.

**Also reported, deciding nothing:** the same with the earlier 167 added; mathematics and programs apart; choosing draw
below and above 16,000; the two question groups apart; tokens saved.

**Not run:** the prompt alone (v1_direct). The question here is the loss against the base.

Computed by `analysis/generalization/long_test.py report`. Seeds 80000 (long1) and 90000 (long2).
