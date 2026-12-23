**NOT RUN.** Stopped on 23 December 2026, 09:45 UTC, after the first training and before any reply: the training target itself was wrong at the end of the thinking (`pin_target.py`), and the loss term below would have made that worse. See `../r10/PLAN.md`.

# Round r9: the stop decision gets its own loss term

Written 23 December 2026, 09:20 UTC, before the training and before any reply of this round.

**After r7.** gate_code2 + penalty 2 passed the rules of r7 as they were written, but only because the grader accepts an answer given inside the thinking. 8 of its replies never closed the thinking, 5 of them graded right. A user would get an empty answer. The stored base did this in 0 of 3,924 replies (12 ran out of tokens instead). From now on such a reply counts as wrong, in every round. Then the arm is 3.2 points below the fresh base (limit 2) and 7.4 on maths (limit 5): **not promising**. gate_code2 goes from -2.7 to -3.4, gate_a2 from -4.3 to -8.9.

**Cause** (`open_thinking.py`, runs/distill/open_code2.log). In all six replies that ended open and were inspected, the base puts 0.999-1.000 on </think> at the end of the thinking and the student 0.46-0.67. The student then writes a junk token and goes on with the answer inside the thinking. The training target at that place is right (the pin), but it is one token among thousands in a loss that averages over tokens.

**Fix.** `--stop-weight 0.5`: per reply, the KL of the stop decision alone, summed over the thinking. Everything else is unchanged.

**Why it may matter more than the 22 replies.** gate_a2 on the 122 maths questions: 22 never closed; the other 100 save 59% with 5 wrong (fresh base: 3 wrong of 122). On choice it saves 50% with 4 wrong of 93. So a = 2 may be affordable on maths and choice. On constraint a = 2 lost 8 points and a = 1 lost 1, so constraint and tool stay at 1.

**Arms**, both v1_direct, 50 steps of 8, lr 1e-4, answer weight 0.5, a = 2 for maths, code and choice, 1 for constraint and tool:
- gate_stop: from v1_a2/step50 on r5, exactly like gate_a2 and gate_code2.
- gate2_stop: from gate_code2/step50 on its own replies (r8), plus the wrong ones of r5. The second round of the same procedure. Rule 3 of r7 gives v1_direct as the teacher: penalty 2 added 2.2 points of tokens at 8k or more, less than 3.

**Questions.** The 439 guard questions, one draw per arm, against the fresh base of r6. Then the 167 long ones for an arm that passes rule 2.

**Rules**, all with an unclosed reply counted as wrong:
1. The fix works if at most 2 of the 439 replies stay open.
2. An arm goes on to the 167 long questions if it is at most 2 points below the fresh base, no task type is more than 5 below, and it saves more tokens than gate_code2 (33%).
3. Promising: rule 2, and on the 167 long questions at least 5 points more tokens saved than v1_direct with the 95% interval above zero, at most 2 points less accurate than v1_direct, and more saved than v1_direct + penalty 2. Then a second fresh draw of the arm and of the base with a new seed, before anything is claimed.
