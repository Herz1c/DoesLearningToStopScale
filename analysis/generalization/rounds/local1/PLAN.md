# local1: correct a wrong reply only where its reasoning goes wrong

Written 29 December 2026, before any reply of this round exists.

**Why.** `gate2_close` saves 26% of the tokens on 390 new long questions and loses 3.8 points [-6.5, -1.2]. The gate pulls a
wrong reply towards the base model over its whole length, thousands of tokens of which most are fine. And it has hardly
seen long questions: 15 wrong long replies in its last round. This round gives it long questions, and asks whether the
correction works better when it is aimed at the place where the reply goes wrong.

The idea of locating the first mistake comes from Chleba/jepa_rsi_llm (preference pairs at the block where a trace derails)
and VPPO (2601.18984). Neither shows that it helps in our setting.

**Training questions.** The mathematics and program questions of the 802 training questions for which a stored base draw has
at least 8,000 thinking tokens and at least one of the two stored draws is right: 166. Two replies each of
`gate2_close/step50`. No held-out question is used.

**Locating the mistake.** For up to 100 wrong replies with at least 2,000 thinking tokens: cut the reply at a paragraph
end near the middle and let the base model finish it four times. At least two of four right means the mistake comes later,
otherwise earlier. Three rounds of halving leave about one eighth of the thinking, the *segment*. The start of the reply
counts as good because the base solves the question at least once in two; if all three cuts are bad, the reply is used
only if both stored base draws are right.

**Arms.** All start from `gate2_close/step50`: 50 steps of 8 replies, same replies in the same order, learning rate 1e-4, repaired
target (`--close prompt --cap 2 --stop-weight 0.2`, a = 2 for maths, code and choice, 1 for constraint and tool).
Each step holds 3 right long-question replies, 3 right replies below 8k from r8 (all task types) and 2 wrong ones.

| Arm | Wrong replies are pulled to the base |
|---|---|
| `whole3` | over the whole thinking, as in the earlier gate rounds |
| `local3` | only in the segment, nothing elsewhere |
| `random3` | in a stretch of the same length elsewhere in the same reply |

A wrong reply has the same total weight in every arm (together a quarter of the step), so `local3` puts about eight times
more on each token of the segment. The answers of wrong replies are not trained on in any arm. `random3` is trained and
tested only if `local3` beats `whole3`.

**Stops before the long test.**
- Fewer than 60 located replies: stop.
- On the 160 held-out selection questions (all task types, one draw): an arm is dropped if more than 2% of its replies
  never close their thinking, if it saves less than 15% of the tokens, or if it is more than 10 points below the stored
  base draws. This only catches broken models; it does not choose between arms.

**Test.** The 390 long questions of long1 and long2, three draws per arm, against the three base draws already there. They have
been used once, to test `gate2_close`; nothing was trained or chosen on them. No base reply is generated again.

**Rules**, applied once, when all three draws are there:
1. Each arm against the base, as in long1: LOSES if the whole interval is below 0; HOLDS if at most 2 points are lost and
   the interval excludes a loss of 5 or more; OPEN otherwise. HOLDS also needs at least 20% of the tokens saved.
2. Aiming helps if `local3` is right more often than `whole3` with the 95% interval above 0. Only then `random3` runs, and the place
   matters only if `local3` also beats `random3` that way.
3. If neither arm is better than `gate2_close` (interval above 0), more rounds of this gate are not the way to fix long
   questions, and this line ends.

**Precision.** About +-2.6 points for any comparison of two arms with three draws each. A gain of 1 or 2 points cannot be shown.

**Also reported, deciding nothing:** whether the student differs from the base more in the segment than other replies do at
the same relative depth (if not, the mistake is not where the training changed the model); maths and code apart; where in
the reply the mistakes sit.

**What I expect.** Both arms recover one or two points, mostly from finally seeing long questions, and save somewhat less or the
same. A clear win of `local3` over `whole3` I give one chance in five.

**Cost.** About 14 hours on the RTX box: 1 replies, 2.5 locating, 2 training, 0.5 check, 8 test.

## Change of 29 December, 22:30 UTC: more replies if the stop rule fires

Made after the 332 training replies and the first of three locating rounds, before any arm was trained or tested. Agreed with
the owner of the project.

`gate2_close` was right in 264 of 332 replies, so there are only 67 usable wrong ones instead of up to 100, and the rule for
unsure cases may leave fewer than 60 located. **If the first stop rule fires**, `gate2_close` answers the same 166 questions
twice more (seed 98000), the wrong ones are located in the same way, and both sets are used together, right and wrong
replies alike. The limit of 60 stays and then applies to both sets together; if it is missed again, the round ends.
If the rule does not fire, nothing changes. Arms, training settings, check, test and rules 1 to 3 stay as written above.
About 3.5 more hours.
