# Round r12 (and r13): does the trained model beat the prompt it was trained from?

Written 23 December 2026, after r11 and before any reply of this round.

**After r11** (167 long questions, one draw, the draw on which the model was chosen):

| Model | Tokens saved, against v1_direct [95%] | Accuracy, against v1_direct | Tokens, against v1_direct + penalty 2 [95%] | Accuracy, against v1_direct + penalty 2 |
|---|---|---|---|---|
| gate2_close | +5.1 [+1.6, +8.7] | -1.2 | +0.3 [-3.5, +4.0] | -3.0 |
| gate_close | +0.4 [-3.4, +4.3] | +1.8 | -4.4 [-8.3, -0.4] | 0.0 |

gate2_close passes rule 3 as written; gate_close does not. The pass is thin: "more saved than v1_direct + penalty 2" holds by 0.3 points, which is noise, and accuracy there is 3 points lower. On long questions the trained model is so far no better than prompt + penalty. Its advantage was seen on the guard questions, mostly constraint tasks (0.0 against -16.4).

**A hole in the comparison.** Plain v1_direct has been tried on only 15 choice, constraint and tool questions outside the long ones, because its long-question result was the weaker one. The constraint loss of v1_direct + penalty 2 may come from the penalty. The trained model therefore has to beat both forms of the prompt.

**Arms and questions.** All 660 held-out questions (val 300, dev 200, selection 160; 167 long), one fresh draw each of v1_direct, v1_direct + penalty 2 and gate2_close/step50. Seed 72000. 109 of the questions were never answered by any shortened model before.

**No new base draws** (this changes the plan in r11). The base has 2 to 4 stored draws on every one of these questions. The fresh base of r6 used 0.975 [0.93, 1.02] of the stored tokens on the 429 questions right in both, and no stored reply with unclosed thinking counts as right. All stored draws of a question are used as its base value. They did not decide which model was chosen: r10 compared with the fresh base of r6, and rule 3 compares with prompts.

**Only r12 and r13 count for the claim.** Earlier draws of these arms are left out, because the model and the prompt were chosen on them.

**The stronger prompt** is the one that is right more often over all 660 in r12. Choosing it on the same data favours the prompt, not the trained model.

**After r12: stop or second draw.** r13 is a second draw (seed 73000) of gate2_close and the stronger prompt on the same 660. No r13 if gate2_close is less accurate than the stronger prompt over all 660 (point estimate) without saving at least 5 points more tokens, or more than 5 points less accurate than it on the long questions. r12 alone can end this line, but cannot prove it: the claim is judged on r12 and r13 together.

**Promising if all three hold on r12 + r13:**

- (a) Against the base over all 660: at most 2 points less accurate, and at least 20% of all tokens saved.
- (b) Against the base on the 167 long questions: at most 2 points less accurate (rule 0b).
- (c) Against the stronger prompt: either more accurate over all 660 with the 95% interval above zero and tokens saved no more than 3 points fewer; or at least 5 points more tokens saved on the long questions with the interval above zero and at most 2 points less accurate there.

(c) fails: training has not earned its place and the prompt should be used. (a) and (c) hold but (b) fails: the training beats the prompt, but long questions still pay for the shorter thinking; reported that way, not as a full success.

**What I expect.** (a) close to the limit, (b) probably fails (first draw: about -5 on the long questions, the prompts -2 to -4), (c) depends on whether plain v1_direct also loses constraint tasks.

**Also reported, deciding nothing:** each task type, the 109 unused questions, slope, open replies.

**Correction, while r12 was running and before any reply was looked at.** Whether a question is "long" is decided by the base's stored draw 0. For the long and short groups, draw 0 is therefore left out of the base value (as in all earlier rounds), because it would make the base look longer and less often right there. Over all 660 every stored draw counts. The rules are coded in `analysis/generalization/verdict.py`, also written before any reply was looked at.
