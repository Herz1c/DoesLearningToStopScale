# Round r6: does the gate stop the accuracy loss?

Written 23 December 2026, 05:47 UTC, before any reply of this round and before the two gated models finished training.

**Questions.** The 439 held-out questions (dev, old validation, selection) that every stored base draw solves: 122 maths, 49 code, 93 choice, 73 constraint, 102 tool. No model here was trained on them. Failures on them count directly as losses.

**Arms.** base (fresh draw, the control), v1_direct + penalty 2, v1_a2/step50 (reused replies where they exist), gate_code2/step50, gate_a2/step50.

**Why.** In r5 v1_a2/step50 was right on 86% of 535 training questions that the base solved twice. Four stored draws elsewhere say the base would score about 95.6%. The losses: constraint 54% (base about 91%), maths 92% (98%), choice 90% (97%), code at 8k or more 68% (74%).

**Rules.**
1. A gated model passes if its accuracy is at most 2 points below the fresh base arm on the 439 questions (paired, 95% interval reported) and no task type loses more than 5 points.
2. It must still save more tokens than v1_direct + penalty 2 on the 61 questions with 8k or more thinking.
3. If both pass, the one that saves more goes on. It then gets the other long questions of r4, where the token rule against v1_direct is decided.
4. If neither passes: continue from the better one with a second round of its own replies on training questions, or lower a on the task type that still loses.
