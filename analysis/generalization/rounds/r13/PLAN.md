# Round r13: the second draw

Written 23 December 2026, after r12 was scored and before any reply of this round. The rules are those of `runs/prompt_screen/r12/PLAN.md`, unchanged.

**r12** (`runs/prompt_screen/r12/verdict.txt`, 660 questions, one draw):

| Arm | Accuracy against the base [95%] | Tokens saved | Long questions: accuracy | Tokens saved |
|---|---|---:|---|---:|
| v1_direct | -2.9 [-5.5, -0.4] | 25% | -0.4 [-6.7, +6.1] | 22% |
| v1_direct + penalty 2 | -4.7 [-7.0, -2.5] | 31% | -7.6 [-13.1, -2.1] | 28% |
| gate2_close | +1.5 [-0.6, +3.6] | 29% | +3.2 [-3.0, +9.5] | 24% |

The stronger prompt is v1_direct (73.0% right against 71.2%). The rule says: second draw.

**Why not stop here.** On the long questions gate2_close was 5.8 points below the base in its first draw (r10 and r11) and is 3.2 above it now. One draw on 167 questions moves that much by chance.

**Arms:** gate2_close and v1_direct on the same 660 questions, seed 73000. No other arm, no other change.

**The claim** is judged on r12 and r13 together with `verdict.py --rounds r12,r13`. The result of r13 alone is reported too, whatever it is.
