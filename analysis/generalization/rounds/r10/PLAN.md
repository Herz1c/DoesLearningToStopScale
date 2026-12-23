# Round r10: the training target repaired at the end of the thinking

Written 23 December 2026, 09:55 UTC, before the training and before any reply of this round. Replaces r9, which was stopped.

**What was wrong** (`pin_target.py`, runs/distill/pin_open.log, pin_r5.log). When the model has its answer, it writes ".\n" and then </think>. At that place in the student's own replies the prompted model gives </think> 1.000, while the base gives "Wait" or "But" about 0.98. The target held </think> at the base's 0.01-0.07 and filled the rest with the prompted model's alternatives, which are all junk, and a = 2 sharpened them: 0.40-0.88 on "\n\n\n", 0.86 on <|endoftext|> in one reply. So the student was taught to write a stray token there. On base replies, where the first training took place, such places hardly occur, which is why v1_a2 closes properly and the gated models do not.

**Repair**, in `target()`:
- `--close prompt`: </think> is held at the probability the prompted model gives it, not the base. The prompted model shortens in proportion (slope 1.00 in r1), so its closing is not a clock. For a wrong reply the target is still the base in everything, closing included.
- `--cap 2`: a > 1 raises no token by more than a factor of 7.4 beyond the prompted model. The target's mass on tokens the base finds very unlikely falls from 0.022 to 0.008 per token on the replies above.
- `--stop-weight 0.2`: the stop decision summed over the reply, now against the repaired target.

**Arms**, both v1_direct, 50 steps of 8, lr 1e-4, answer weight 0.5, a = 2 for maths, code and choice, 1 for constraint and tool:
- gate_close: from v1_a2/step50 on r5.
- gate2_close: from gate_code2/step50 on its own replies (r8), plus the wrong ones of r5.

**Questions.** The 439 guard questions, one draw per arm, against the fresh base of r6. Then the 167 long ones for an arm that passes rule 2.

**Rules**, unchanged from r9, an unclosed reply counts as wrong:
1. The repair works if at most 2 of the 439 replies stay open.
2. An arm goes on to the 167 long questions if it is at most 2 points below the fresh base, no task type is more than 5 below, and it saves more tokens than gate_code2 (33%).
3. Promising: rule 2, and on the 167 long questions at least 5 points more tokens saved than v1_direct with the 95% interval above zero, at most 2 points less accurate than v1_direct, and more saved than v1_direct + penalty 2. Then a second fresh draw of the arm and of the base with a new seed, before anything is claimed.
4. New risk, because closing is no longer held at the base: if the slope is below 0.8 the model is learning a clock again and the arm is out, whatever its accuracy.

## Added 23 December, 10:07 UTC, after the training of gate_close and before any reply

The stop term is close to 0 on right replies, but on 13 wrong replies it is 0.3-10.6, because the student closes there and the base would go on. Those few replies dominate their steps. After three of them in a row (steps 31-33) the right replies drift as well for three steps (0.3-0.6 per reply, steps 36-38), then recover. Step 50, the checkpoint tested here, comes straight after such a push (6.8).

**Prediction:** if gate_close leaves replies open or runs on for too long, this is the first suspect. The remedy would be the stop term on right replies only, not another change of the target. If replies close properly, the side effect does not matter.
