# short1: fine-tune the base model on its own shortest right replies

Written 30 December 2026, before any reply of this round exists.

**Why.** Three rounds of the gate save a quarter of the tokens and lose about 3 points on long questions, and local1 ended that
line. This round tries the simplest other way to make a model shorter with its own words: answer each training question
several times, keep the shortest right replies, and fine-tune on them, thinking and answer. No prompt and no second model
is involved. Chleba/jepa_rsi_llm reports its largest saving from a similar step (30%, short replies with a cap of 4k to 12k tokens).

**What it can reach at most.** From stored base draws of questions with 8k tokens or more: the shortest right one of four has
0.82 of the average length for maths and 0.88 for code. With eight draws I expect about 0.75 and 0.8. Even a perfect copy
would save about a quarter on maths and a fifth on code, less than `gate2_close` does on maths (40%), where it also loses accuracy.

**Replies.** The training questions for which at least one of the two stored base draws is right (about 620 of 802, all task types).
Six more draws of the base each, so eight in all. No held-out question is used.

**What is trained on**, per question:
- At least 4 of 8 right: the two shortest right replies. **Limit for maths:** none shorter than 0.7 times the average length of the
  question's right replies.
- Fewer than 4 right: one right reply, the one of middle length (of two, the longer). Where the base is unsure, the model should learn to be right,
  not to be brief. (Round r5: brevity cost accuracy where the student was wrong.)

**Training.** From the base model, a new adapter of the usual size (rank 16), learning rate 1e-4, batches of 8, three passes over the
data, saved after each pass. Loss: negative log-likelihood of the reply, divided by the square root of its length, so that short and
long replies move the model about equally. Nothing special is done to `</think>`; extra weight on it collapsed runs 04 and 06.

**Check** on the 160 held-out selection questions, two draws of each of the three saved models, against the two stored base draws.
A model is dropped if more than 2% of its replies never close their thinking, if it saves less than 10% of the tokens, or if it is
more than 6 points below the base. Of the rest, the one that saves most goes to the test.
**If none is left, the round stops there**, without the test.

**Test.** The 390 long questions of long1 and long2, three draws, against the three stored base draws. They have tested three models so
far (`gate2_close`, `local3`, `whole3`); nothing was trained or chosen on them.

**Rules**, applied once, when all three draws are there. Tokens are thinking and answer together.
1. Against the base: LOSES if the whole 95% interval is below 0; HOLDS if at most 2 points are lost, the interval excludes a loss of 5
   or more, and at least 10% of the tokens are saved; OPEN otherwise.
2. Against `gate2_close`: more accurate if the interval is above 0.
3. Only if rule 1 says HOLDS: the base model with the prompt `v1_direct` answers the same questions three times (about 4 more
   hours). Training is worth it only if it beats that prompt: right more often with the interval above 0, or at least 5% fewer
   tokens with the interval above 0 and at most 2 points fewer right. If rule 1 does not say HOLDS, this line ends.

**Precision.** About +-2.6 points on the test, +-5 on the check. A loss of 1 or 2 points cannot be told from none.

**Also reported, deciding nothing:** maths and code apart; how short the chosen replies are; how far training moved the weights,
because the RL runs may have trained too little (2.5 of the report).

**What I expect.** Most likely too little saving. Choosing 1 of 8 replies tells the model very little per reply, far less than the gate's
target for every token. I give one chance in three that a saved model saves 10% and reaches the test, and one in five for HOLDS.

**Cost.** About 14 hours on the RTX box: 5.5 replies, 2.5 training, 1 check, 4 test. About 9 if the check stops it.
