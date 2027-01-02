# Short chains, long tests: registration

Written before anything of it was run. Changes after the first real stage has started go to the end of this file, with date and reason.

This is a study of its own. The Settle study (`PREREGISTRATION.md`, Qwen3-4B) is apart from it; nothing here reads or writes its results, except that the questions drawn for it are left out here.

## Question

One recipe should shorten reasoning on tasks that need 1,000 tokens and on tasks that need 100,000, trained on replies that fit into a normal training length. Which simple way of making the training replies still holds on questions far longer than those it was trained on?

This round is a **screening**: one model (Qwen3.5-4B, revision `851bf6e8`), one training seed, seven arms. It says which one or two ways deserve three seeds and larger models. It is not evidence that a method works.

## Stage 1, `measure`: how long does the base think

360 new questions (200 mathematics, 100 multiple choice, 60 programming), clear of all earlier studies (fewer than 15% of a question's 8-grams in common) and of both candidate lists of the Settle study. Four replies each, limit 100,000 tokens, temperature 1.0, top-p 0.95, top-k 20. Two more each with the presence penalty of 1.5 that the model card recommends.

Decided by rule, not by looking:

- **Sampling.** No presence penalty, unless at least 10% of the replies run into the limit without it and the penalty at least halves that share (same questions, first two replies).
- **Training length.** 8,192 tokens if at least 40% of the mathematics and choice questions have all four replies inside it; otherwise 16,384.
- **Length bands** of the questions, by the mean thinking of these four replies: under 2k, 2-8k, 8-32k, 32-100k. The arms are compared on other replies, so no question is put in a band by the replies it is judged on.
- **Too few long questions.** With fewer than 30 mathematics and choice questions beyond 8k, no arm can go on: harder questions or a larger model come first.

Before that: the engine (vLLM) and the trainer (Transformers) have to give the same log-probabilities, for the base and for a merged checkpoint. More than 0.10 nats a token apart on average stops everything. So do wrong gradients from the fast kernels for the linear attention: their cosine to a gradient worked out in 32 bits without them may be at most 0.02 below that of plain PyTorch in 16 bits, and not below 0.90, over all weights and for each kind of layer. (Changed on 2026-12-31, after a smoke run and before any real stage. The first version compared the kernels with plain PyTorch, both in 16 bits, with a limit of 0.95. The smoke run gave 0.98 over all weights and 0.951 for one kind of layer, with no way to tell rounding from a fault.)

## Stage 2, `first`: seven arms

650 other new questions (400 mathematics, 250 multiple choice). The base answers each 8 times, and 4 times with a sentence that asks for brevity, within the training length. Programming is not trained on. It is kept as an unseen domain for the arms that go on.

| Arm | Learns from | Keeps the base's behaviour by |
| --- | --- | --- |
| A | a random right reply of its own | - |
| B | its shortest right reply | - |
| C | as B | KL to the base on one ordinary reply of the same question |
| C2 | as C | the same, and on 2 further questions an update without a reliable answer |
| D | as B, but only questions right in at least 7 of 8 replies | as C2, on the same further questions |
| E | its shortest right reply written under the request for brevity, learned without that request | - |
| F | where its own answer no longer changes: when to stop, not what to write (Settle, [2609.38997](https://arxiv.org/abs/2609.38997)) | KL to the base at every other token |

- A, B and E choose among **four** replies each, from the **same questions**: those with a right reply among the four ordinary and among the four brief ones. Four of one kind and eight of the other would favour one arm.
- A question gives a target only if **all eight** ordinary replies ended inside the training length. Otherwise the limit would pick the short replies, and even arm A would teach shortness. The price: the targets come from questions the model finds short. That is the point of the test on long ones.
- Fewer than 100 such questions: the experiment stops there.
- 150 updates of 8 questions, equal for the arms A to E; the same questions in the same order for A, B, C, C2 and E. Loss: mean over the tokens of a reply, then over replies. KL(base || model), weight 1. LoRA rank 16, alpha 32, on attention and MLP projections; AdamW 1e-4. In this family only 8 of 32 layers have ordinary attention; in the other 24 the adapter sits on the corresponding projections of the linear attention.

**Arm F** was added on 2026-12-30, before anything of this study was run, and after the Settle study's replication on Qwen3-4B was known: 39.9% fewer tokens, as published, but −10.2 points by our count, 8.9 of them right answers that closed their thinking twice. The published settings are kept: stop weight 0.10, KL weight 0.20, LoRA rank 32, alpha 64, AdamW 3e-4, 375 updates, three passes over 1,000 chains. So F differs from the other arms in more than its idea, and is compared as a whole method.

- Its chains are the same ordinary replies, all 8 of 125 questions, those right in 25-75% of the replies first. Chains cut by the training length are among them, as in the paper. An answer is forced at up to 40 places of each; a place says "stop" if that answer and all later ones equal the last. Whether it is right plays no part.
- **One `</think>` a reply.** Once F has closed its thinking, a second `</think>` is forbidden while it writes. That is part of the method here, not of the paper. It removes the mark, not the thinking: what F still works out inside its answer counts as tokens, and the mean length after the first `</think>` is printed for every arm.
- Two technical differences: the chains were sampled with top-p 0.95 and top-k 20 instead of top-p 1.0, and with a presence penalty (if stage 1 chooses it) the count starts anew after `</think>`.

**Test.** The 300 mathematics and choice questions of stage 1. Eight fresh replies of the base, four of each arm, four of the base under the brief request; limit 100,000. As a further comparison the base's own replies are cut after 2k, 4k, 8k, 16k and 32k tokens and made to answer.

**What is reported**, whatever comes out: tokens saved and change of accuracy, paired by question with 95% bootstrap intervals, for all questions, each band, mathematics and choice apart, long mathematics, and questions the base solved only after 8,192 tokens; right answers within each budget from 2k to 100k; the pairs B-A (does choosing short replies matter), E-B (does the brief request do better than selection), C-B (does KL protect), D-C2 (does it help to shorten only what is reliable), F-B (learning when to stop against learning from short replies).

A reply that does not end within the limit counts as wrong, with the tokens it used. So does one that closes its thinking more than once: what follows the first `</think>` is what a user is shown. Because that rule can decide a comparison by itself, the share of such replies and the accuracy without the rule are printed for every arm. The rule for going on uses the strict count.

## Who goes on

At most two arms, those furthest above the fixed limits, that on questions beyond 8k

1. save at least 10% of the tokens, with the whole interval above 0;
2. lose at most 3 points of accuracy, also in mathematics alone, with a lower bound above -8;
3. are more often right than the base stopped after a fixed number of tokens, at the same mean number of tokens;
4. are not beaten by the brief request in both tokens and accuracy.

At least 30 such questions are needed, 15 of them mathematics. If no arm passes, that is the result, and no rule is loosened afterwards.

These intervals are too wide to show that nothing was lost: about 100 long questions with four replies give roughly ±6 points. "Goes on" means worth a proper test, nothing more. The tables of all seven arms are published either way.

**Not in this round:** how strongly the learned change is applied (scaling the adapter), a second seed, programming, other models. They follow for the arms that go on.

## What we expect

Written down to be held against us. A saves next to nothing. B saves 10-25% on short questions and less on long ones. E saves most and loses most on long questions. C keeps accuracy better than B and saves a little less. D and C2 come out close. F saves most on long questions, 25-40%, and loses 2-5 points there. The likeliest disappointment is that no arm beats a fixed limit on long questions.

## Running it

In a clone of its own, never in the folder the Settle study runs from (the program refuses that).

```bash
export SOURCES=/path/to/sources SETTLE_RUN=/path/to/settle-clone/runs/settle
python chains/short.py prepare
python stopping/short_test.py
SMOKE=1 python chains/short.py all --cards 0
python chains/short.py measure --cards 0
python chains/short.py first --cards 0,1
```

`data/`, `bench/` and `bench_reference/` are those of the Settle study. Results: `runs/short/measure.md`, `runs/short/bank.md`, `runs/short/first.md`. Estimated at 4 and 19 card hours; the first stage measures the real speed.

## Added on 2026-12-31, while `first` was running

Known when this was written: `measure.md`, the bank's counts, and the grades of the base, of the base with the presence penalty and of the brief request. No result of any arm was known. Nothing of the running stage changes: not its code, its sampling, its grading or its rule for going on.

**What was seen.** On the same questions the presence penalty of 1.5 saves 21% of the tokens [18; 25]. In mathematics it goes with 91.2% right instead of 86.2%, and 99.2% instead of 94.6% of the replies end. (By length band the saving is overstated, because the bands come from the same replies it is compared with.) The registered rule still chose sampling without it, since only 4.6% of the replies ran into the limit. In multiple choice the base names the right option in 91.0% of its replies, but only 63.1% also have the closing line exactly as asked for. In mathematics the two differ by 0.4 points.

**1. The arms that go on are tried with the penalty as well.** It is a setting anyone can switch on without training, so an arm that only unlearns running in circles would be worth nothing.

- After `first`: each arm that goes on (at most two) with 4 replies a question and the base with 8, all with the presence penalty of 1.5, on the same 300 questions, limit 100,000, new seeds. For F the count starts anew after `</think>`. About 5 card hours. If no arm goes on, this is not run.
- An arm **holds with the penalty** if, against the base with the penalty and on the questions beyond 8k, it saves at least 10% of the tokens with the whole interval above 0, and loses at most 3 points of accuracy, also in mathematics alone, with a lower bound above -8.
- An arm that goes on but does not hold is reported as no better than a sampling setting for this purpose, and does not get three seeds or a larger model.
- Each arm without the penalty is also reported against the base with it.

**2. From the next round on, format is counted apart from knowledge.** In multiple choice a finished reply is right if its last stated option is right. How often the closing line is exactly as asked for is reported beside it. The same count is used to choose training replies and questions. A second `</think>` still counts as wrong.

**How to read this round.** The arms A to E learn from replies that kept the format, so they can gain many points in multiple choice without knowing more. The columns "all", "choice", "<2k" and "2-8k" of `first.md` are therefore to be read with the accuracy that ignores format, which is printed for all questions together. The rule for going on rests on the 192 long questions, 182 of them mathematics, and is hardly touched. Two arms are affected in their training: the "intermediate difficulty" of F and the "reliable" questions of D were counted with the format, so F may have learned from easy questions whose format wavered, and D left out some that the model knows. That is a fault of the design, and it stays in this round.

## Added on 2027-01-01, before the run with the penalty

Known when this was written: all of `first.md`. B and E go on.

**How the run with the penalty is done.** It is the stage `penalty` of `chains/short.py`, in the folder that holds the first two stages: 2,400 replies of the base and 1,200 each of B and E, about 5 card hours. It writes `penalty.md`. The code of the finished jobs is not touched.

**Which count its rule uses.** Point 2 above left open whether this run belongs to "the next round". It does: multiple choice is judged by the last stated option. The verdict by the strict count is printed beside it, and if the two differ, that is reported. As in the first round, the lower bound of -8 is that of all long questions; the interval for mathematics alone is printed.

**What was seen already**, after the results: the measuring replies with the penalty (two a question, other seeds) held against the first round's base. On the 182 long mathematics questions the penalty alone saves 19% [15, 22] and goes with +3.6 points [+1.6, +5.6]. Against those replies B saves nothing more (-2% [-9, +3]) and is 2.6 points less often right [-4.9, -0.5]; E saves 7% [1, 13] and is 3.2 points less often right [-5.4, -1.2]. So the likeliest outcome is that an arm holds only if the two savings add up.

## Added on 2027-01-01, second part: the fixed limit, and arm E again

Known when this was written: all of `first.md` and `penalty.md`. With the penalty E saves 26.1% [23.1; 29.1] on the 192 long questions, with -0.2 points [-2.0; +1.6]; B saves 13.6%. Nothing of what follows had been run. Only E goes on from here: the bar for B was the same, but E saves twice as much at the same accuracy.

**Why.** Three things are open. (a) Without the penalty E had no lead over the base stopped after a fixed number of tokens (long mathematics: +0.1 points). With it that was not measured: the limits known so far cut replies without the penalty. A rough estimate from their accuracy gives E a lead of one to two points. (b) E was picked as the best of seven on these very questions, with one training seed. (c) Programs and easy questions were not tried, and only 11 questions needed less than 2,000 tokens.

**Right** means from here on: the last stated answer, or the last program, is right, the reply ended, and its thinking was closed once. How often multiple choice keeps the format asked for is printed beside it.

### Stage `limit`, about 1.4 card hours

The replies of the base with the penalty (8 a question) and of E with it (4) on the 300 questions of the first round are cut after 8,192, 12,288, 16,384, 24,576 and 32,768 thinking tokens, closed, and made to answer. Between two limits the base's accuracy is taken as a straight line. The **lead** is E's accuracy minus the base's on that line at E's mean number of tokens, with a 95% bootstrap interval over questions. On the long questions E is *better* if the whole interval is above 0, *worse* if it is below, otherwise *undecided*. If it is worse, the next stage is not run. E under the same limits is printed too, but decides nothing. A forced answer gives no written solution, so the limits are charged about a thousand tokens less than a full reply; that is in their favour.

### Stage `again`, about 12 card hours

- **Questions:** 530 new ones, clear of everything before, both lists of the first round included: 200 mathematics and 60 multiple choice from the same sources, 120 programs, and 150 easy ones (75 from GSM8K's test set, 75 from the two lowest levels of HARP, which were left out until now). None of them was looked at.
- **Models:** E with the training seeds 0 (the model of the first round), 1 and 2. The training replies stay the same, chosen with the format as in the first round: a seed changes the order of the questions and the start of the adapter, nothing else. That departs from point 2 of 2026-12-31, because this is a repetition.
- **Replies:** all with the penalty, limit 100,000. The base answers 12 times: the first 4 only give a question its length band, the other 8 are compared. Each seed answers 4 times.
- The limits of the stage before are applied to the base's 8 replies. Not to programs, where a forced answer is no fair try.

Long questions are those of mathematics and multiple choice beyond 8,192 tokens; programs are counted apart. The rules:

1. **E repeats** if, on long questions, every seed saves at least 10% with its whole interval above 0 and loses at most 4 points, and all seeds together lose at most 2 points, also in mathematics alone, with a lower bound above -4.
2. **Against the limit:** better, worse or undecided, as above, all seeds together.
3. **Programs** and **easy questions**, each by itself: *holds* if all seeds together save at least 10% with the whole interval above 0 and lose at most 3 points, with a lower bound not below -8.

**On to a larger model** if E repeats and its lead on long questions is above 0. If E repeats without such a lead, the claim is only that it shortens without being told how long to think. Rule 3 decides what may be claimed about programs and easy questions, not whether E goes on. Fewer than 30 long questions: no verdict. Everything is reported, whatever comes out.

**Expected:** E repeats with 22-30% saved on long questions. Against the limit it is undecided with a lead of one to two points. Easy questions hold clearly, 35-55% saved. Programs are the most doubtful: 10-25% saved, and a loss of 2-5 points would not surprise.

## Outcome of the rounds up to 2027-01-01

All numbers are with the presence penalty of 1.5 in both the base and E, and were recomputed from the grades by a second script. Tables: `results/short-chains/limit.md` and `again.md`.

**On to a larger model: yes.** E repeats, and it is better than a fixed limit.

| New questions, three training seeds | tokens saved | accuracy, points |
| --- | ---: | ---: |
| long, beyond 8,192 tokens (224) | 26% [24; 28] | -0.4 [-1.7; +0.9] |
| of these 32-100k (29) | 21% [16; 26] | -2.9 [-6.8; +0.6] |
| easy (150) | 41% [37; 46] | +0.1 [-0.7; +0.8] |
| programs, never trained on (120) | 28% [24; 31] | +6.7 [+4.0; +9.4] |

- By seed, the long questions save 24%, 26% and 28%.
- At the same number of tokens E is 5.1 points [2.6; 7.6] more often right on them than the base stopped after a fixed number of tokens. On the questions of the first round it was 2.8 [0.3; 5.5].
- Against what was expected: the lead over the limit is larger than the one to two points written down, and programs gained instead of losing.

**How far this goes.**

- One model of 4B, and one set of 286 questions with training replies. The seeds change the order of the questions and the start of the adapter, not the replies.
- The saving falls with length: 60% below 2k tokens, 53% at 2-8k, 28% at 8-32k, 21% at 32-100k.
- Beyond 32k there are 29 questions. A loss of several points there is not ruled out.
- Much of the gain on programs is in finishing: 6.2% of the base's replies hold no program, 2.2% of E's. Of the replies with a program 62.3% and 64.8% are right. With a second `</think>` allowed the gain is 5.0 points.

## Added on 2027-01-02: the public sets of ThinkingCap

Known when this was written: everything above. No reply of Qwen3.5-4B or of E to any of these sets has been seen.

**Why.** E saves 26% on long questions, but it was measured on our own questions: contest mathematics, medical multiple choice, programs. ThinkingCap-Qwen3.8-27B, the best known model of this kind, was measured on twelve public sets. Before a larger model is trained, this asks where our recipe falls short of it, with the three finished seeds of E and without any training.

**This is no contest.** ThinkingCap is another and larger model, and its numbers are its maker's. Two distances are compared, each from its own base: how much shorter, and at what price. Only both on the same 27B, in one harness, can say which is better. That comes after this.

### Stage `public`, about 8 card hours

- **Sets:** AIME 2026 (30), HMMT February 2026 (33), HMMT November 2025 (30), LiveCodeBench v6 (175), IFBench (300), and 1,000 questions of MMLU-Pro drawn in proportion to its categories. Prompts and graders are those of `evaluation/reference.py`. Six of their twelve sets are missing: GPQA-Diamond needs terms accepted by a person; the others are long documents, images, other languages and agents.
- Questions that share 15% or more of their 8-grams with a training question are left out, and counted.
- **Replies:** base and E with the presence penalty of 1.5, limit 100,000 tokens (theirs: 253,952, and no penalty is mentioned). Mathematics: 8 of the base and 4 of each seed; programs and instructions: 4 and 2; MMLU-Pro: 2 and 1.
- **Tokens** are those of the thinking, as they count them. All tokens are in `public.json`.
- **Right** means what it meant in `again`: the last stated answer is right, the reply ended, its thinking was closed once. What the benchmark itself counts, its format included and a second `</think>` no fault, is printed beside it.

**The rule**, for each of four groups, all seeds together. ThinkingCap's numbers are from its model card; in mathematics every question counts the same.

| Group | ThinkingCap: thinking saved | accuracy | E is on their level with |
| --- | ---: | ---: | --- |
| mathematics (three sets) | 26.5% | -2.0 | at least 21.5% saved, at most 3.0 points lost |
| programs (LiveCodeBench) | 20.3% | +0.1 | at least 15.3% saved, at most 1.9 points lost |
| instructions (IFBench) | 46.4% | 0.0 | at least 41.4% saved, at most 2.0 points lost |
| knowledge (MMLU-Pro) | 57.3% | -0.9 | at least 52.3% saved, at most 2.9 points lost |

That is: at most 5 percentage points less saved than theirs, with the whole interval of the saving above 0; and at most 2 points more lost than theirs, never more than 3, with a lower bound not below -6.

**What follows.**

- On their level in all four: the recipe goes to the larger model as it is.
- Behind in a group: the next round on the 4B adds questions of that kind to the training, before any larger model. They come from other sources and are kept clear of these sets.
- These sets show what to change, so they no longer prove that the change is good. A changed recipe is judged on new questions of our own first, and meets these sets once more at most on the 4B. Every look is reported.

**Expected:** mathematics on their level, 20-28% saved with 1-2 points lost. Programs on their level, 18-28%. Instructions in doubt: 25-45% saved, and a loss of 1-4 points would not surprise, because E never saw such a task. Knowledge saves too little: 40-50%, at about the same accuracy. With 93 questions in mathematics and 175 programs, a loss of 2 points is within the noise.

### Outcome of `public`, 2027-01-02

Recomputed from the grades by a second script; every number of the table agrees. The tables are added to `results/short-chains/` with the run's other results.

**On ThinkingCap's level in programs. Behind in mathematics, instructions and knowledge, each time because too little is saved.** So by the rule there is another round on the 4B before a larger model.

| Three seeds of E against the base, both with the penalty | thinking saved | accuracy, points | ThinkingCap |
| --- | ---: | ---: | ---: |
| mathematics (93) | 17.9% [15.1; 20.7] | +2.2 [-0.8; +5.4] | 26.5% / -2.0 |
| programs (175) | 21.8% [18.3; 25.3] | +3.3 [+0.4; +6.0] | 20.3% / +0.1 |
| instructions (300) | 7.3% [1.0; 13.1] | +2.3 [-0.1; +4.9] | 46.4% / 0.0 |
| knowledge (1,000) | 27.4% [25.2; 29.3] | +1.0 [-0.2; +2.2] | 57.3% / -0.9 |

Against what was expected: only programs came out as written down. The saving was overestimated in the other three groups, and the run took 17.7 card hours instead of 8.

**Found afterwards, in the grades. None of it was planned, so it suggests what to try and proves nothing.**

- **The gain in accuracy is a gain in finishing.** In mathematics 5.5% of the base's replies and 1.8% of E's hit the limit of 100,000 tokens, in programs 13.4% and 6.4%. Of the finished replies, 78.9% and 78.2% are right in mathematics, 64.7% and 63.4% in programs. With a higher limit, such as ThinkingCap's 253,952, part of the gain could go away.
- **Instructions are a matter of endless replies.** 12.7% of the base's replies and 12.6% of E's never end, and they hold 63% of the base's thinking. On the 206 prompts where neither ever hit the limit, E saves 19%.
- **E never saw such questions.** A question could carry a training reply only if all 8 ordinary replies ended within 16,384 tokens. In the first round's test that holds for 27 of 133 questions of 8-32k and for none of 59 beyond.
- **E saves about as much as its kind of training reply is shorter.** In the first round's test (without the penalty), the shortest right one of four brief replies is 50% shorter than the mean right reply at 2-8k, 37% at 8-32k and 22% beyond. E saved 45%, 32% and 17% there. Long questions trained in the same way would therefore not be enough by themselves: the replies to learn from have to get shorter too.
- **The 4B thinks longer than the 27B.** Its base spends 42,000 tokens on a question of the mathematics sets, Qwen3.8-27B 18,000. On the questions where the 4B needs 16-32k, E saves 23%; beyond 64k, 11%.

## Added on 2027-01-02, second part: a wider round and a second step

Known when this was written: everything above. No reply to any of the new questions has been seen.

**Why.** E loses no accuracy but saves too little in mathematics, instructions and knowledge. Two causes were suggested by the grades, and this round tries both:

1. **E never learned from long questions, nor from instructions, programs or general knowledge.** Now it does.
2. **E saves about as much as its training replies are shorter, and on long questions those are not much shorter.** So there is a second step: the model that is already short writes the next training replies.

### Stage `wide`, about 15 card hours

**Questions, all new:** 130 of each kind for training and 80 of each kind for the test, clear of every earlier question of this project, of ThinkingCap's sets and of each other (the 15% rule).

| Kind | From | Right means |
| --- | --- | --- |
| math | DeepMath, HARP, as before | the value is right |
| programs | CodeContests (Codeforces up to 2021), as before | passes the tests |
| instructions | tasks of Dolly with one or two of our own 14 rules that a program can check | follows every rule, in at least 20 words |
| knowledge | SuperGPQA, easy and middle, 8 to 10 options, in turns by discipline | the right option, whatever the format |

- None of the 14 rules is one of IFBench's. Nine are trained on, the test uses only the other five. A rule says nothing about whether the reply is good otherwise.
- SuperGPQA is itself a benchmark. Using it here means that no model of this project can be measured on it any more.

**Training replies.** 8 replies to every training question under the request for brevity, with the penalty, limit 49,152 tokens. The target is the shortest right one, if at least 2 are right. Whether the base's ordinary replies end is no longer asked: that rule had kept out every long question. One ordinary reply a question only shows how much shorter the targets are. Fewer than 40 targets in any kind: the round stops.

| Arm | Who wrote the replies it learns from |
| --- | --- |
| E | as it is: seed 0 of the first round |
| W | the base |
| W2 | W, under the same request; where W has no two right replies, the target of W stays |

W and W2 both start from the base and have the same questions, updates, order and settings. So W2 against W is the second step alone. 240 updates of 8 questions, two of each kind, so a question comes about four times, as in E; everything else as for E. No question of E's training is used again.

**Test.** 320 questions: 6 replies of the base, of which 2 only give a question its length, and 4 of E, W and W2. Limit 100,000 tokens, with the penalty. Counted are thinking tokens. The mean over the four kinds counts every kind the same.

**The rule.** An arm holds if

- its mean saving is at least 5 percentage points above E's, and it is shorter than E with the whole interval;
- its mean accuracy is at most 2 points below the base's, with a lower bound not below -4, and in no kind more than 6 points below. (With 80 questions a kind is uncertain by 4 to 5 points, so this only catches a collapse. The public sets are stricter.)

Of the arms that hold, the one that saves more goes on. If none holds, E stays the recipe, and there is no stage `meet`.

### Stage `meet`, about 11 card hours

Two more training seeds of that arm, with the same training replies, and all three seeds on ThinkingCap's six sets, with the questions, settings and rule of `public`. The base's and E's replies there are used again. This is the one further meeting with these sets that was allowed.

**What follows.** The larger model gets the new arm if it loses too much in no group and saves more than E in at least three of the four. Otherwise it gets E. Either way the work on the 4B ends here, also if ThinkingCap's level is not reached everywhere: what is missing is then written down and taken along.

**Expected.** On the new questions E saves 20-28% on average, W 30-36%, W2 38-46% with 1-3 points lost. W holds with about 65%, W2 with about 50%. On the public sets mathematics and programs should reach ThinkingCap's level; knowledge, at 52%, and instructions, at 41%, probably not. All four: about 15%. The hours could be half as many again, because the last round took twice what was written down: endless replies are slow.

**What this cannot show.** One model, one set of training replies for each arm, and one seed in the choice between W and W2. W differs from E in its questions, in their length and in the penalty while its replies were written, all at once: if it is better, this does not say which of them did it.
