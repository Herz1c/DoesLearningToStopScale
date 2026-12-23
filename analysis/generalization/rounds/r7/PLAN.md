# Round r7: the gated model on long questions, and with the word penalty

Written 23 December 2026, 07:39 UTC, before any reply of this round.

**After r6.** Neither gated model passed. gate_code2 is 2.7 points below the fresh base (limit 2) and 7.5 on choice (limit 5), and saves as much at 8k or more as v1_direct + penalty 2 (34% against 35%), not more. gate_a2 looped on 9 of 439 questions and is dropped. gate_code2 has the fewest failures of all shortened arms: 22, against 27 for v1_direct + penalty 2, 44 for v1_a2, 10 for the base.

**Arms.** New replies only; everything drawn before is reused.
- gate_code2 on the held-out questions of 8k or more that it has not seen (with r6: 167).
- gate_code2 with penalty 2 while generating, no prompt: the 439 guard questions and the 167 long ones. Reason: the penalty cost nothing on maths and code in r6, and the gate repaired constraint tasks (4 failures of 73 against 15).

**This departs from rule 3 of r6**, which sent only a passing model to the long questions. gate_code2 on them is therefore a measurement, not a confirmation. It is cheap and it is the failure this work is about.

**Rules.**
1. An arm is **promising** if all three hold: (a) on the 439 guard questions at most 2 points below the fresh base of r6 and no task type more than 5 below; (b) on the 167 long questions it saves at least 5 points more tokens than v1_direct with the 95% interval above zero, and is no more than 2 points less accurate than v1_direct; (c) it saves more there than v1_direct + penalty 2.
2. A promising arm gets a second, fresh draw with another seed on the same questions, together with a second base draw, before anything is claimed: the arms were chosen on these questions.
3. If penalty 2 adds at least 3 points of tokens at 8k or more and costs at most 1 point on the guard questions, the teacher of the second gated training is v1_direct + penalty 2; otherwise it stays v1_direct.

**Round r8**, queued behind this one: gate_code2 answers the 535 training questions of r5, as data for that second training. It is not an evaluation.
