# Round r14: does training on short replies carry over to long problems?

Written 23 December 2026, before any reply of this round. It is stage 1b of the report, so far checked only on stored replies.

**Why.** This is the question the whole analysis started from. Our stop-point training did not carry over to problems longer than those it was trained on.

**Arm.** `v1_a2_short/step50`: the same training as `v1_a2`, but only on replies with less than 8k thinking tokens. One draw on the 193 questions of r3 and r4 (167 with at least 8k base thinking tokens, 26 shorter), seed 74000.

**Compared with** the stored replies of `v1_a2/step50`, which was trained on all lengths, on the same 193 questions (r3, r4), and with the stored base draws 1-3. Nothing else is generated.

**Rule.** The method carries over in length if, at 8k and above, the short-trained model keeps at most 0.85 of the base's thinking tokens and its slope is 0.9 to 1.1 (stage 0a), and it saves at most 10 points fewer tokens there than `v1_a2`. The 10 points are my choice.

**Not a test of accuracy.** Neither model has the gate, and `v1_a2` lost 7 points on the long questions. Accuracy is reported but decides nothing. The result does not touch the claim about `gate2_close`, which rests on r12 and r13.

**What I expect.** It carries over: on stored replies the shift above 8k was as large as that of `v1_a2`.
