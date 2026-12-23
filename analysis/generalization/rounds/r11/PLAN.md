# Round r11: both repaired models on the long questions

Written 23 December 2026, 10:59 UTC, after r10 and before any reply of this round.

**After r10** (439 guard questions, strict grading, fresh base of r6 97.7%):

| Model | Points against the base [95%] | Worst task type | Saved, all | Saved at >=8k | Slope | Open replies |
|---|---|---|---|---|---|---|
| gate2_close | -0.5 [-2.5, +1.6] | tool -2.0 | 40% | 35% [27, 43] | 0.84 | 0 |
| gate_close | -1.8 [-3.9, +0.2] | choice -3.2 | 38% | 35% [28, 41] | 0.85 | 0 |

Both pass rules 1, 2 and 4 of r10. The prediction about gate_close (open replies because of the last training step) did not come true. **Caution:** at >=8k neither saves more tokens than v1_direct + penalty 2 on these questions (+0.1 and -0.6 points, +-8); their advantage there is accuracy. The slope is also under the 0.9 of stage 0a: the cut is somewhat deeper on long problems than on short ones.

**Questions.** The same 112 as for gate_code2 in r7: 106 long ones that r10 did not contain, and 6 shorter ones (corrected after the start, before any result; the first version said 112 long ones). One draw per model. With r10 this gives the same 167 as for every other arm. Seed 71000.

**Rule 3 of r10, unchanged.** Promising if, on the 167: at least 5 points more tokens saved than v1_direct with the 95% interval above zero, at most 2 points less accurate than v1_direct, and more saved than v1_direct + penalty 2.

**Main model, named now:** gate2_close, because it is the more accurate one in r10. gate_close is reported beside it. If only gate_close passes, that is one of two tries and I say so.

**Then** round r12, only for a model that passes: a second draw with a new seed of that model, of the base and of v1_direct + penalty 2 on the same questions. The claim rests on that draw alone, because the model was chosen on the first one.
