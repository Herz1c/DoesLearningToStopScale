# Pre-registration

What counts as success, and how choices are made, written down **before** the results they apply to. The git
history of this file is the timestamp: a rule counts as pre-registered from the commit that first contains it.

Changes are appended as dated amendments; nothing is rewritten after a result is in.

## Status of earlier claims (stated plainly)

The README says the 1.7B and 4B success criterion was fixed before the results. It was, in my private research
log (1.7B: 2026-10-12; 4B: 2026-11-15, before any 4B training result). That log is not public, and in this
repository's history the criterion first appears in the same commits as the results (`d66f054`, `d6e7ffe`).
**So for 1.7B and 4B the pre-registration is self-reported and cannot be verified from outside.** The criterion
was the same both times: at least 30% of tokens saved and at least −1.5 pp average accuracy on the mean of two
full evaluations, and a HumanEval interval that covers zero.

From this file on, criteria are committed here before the runs they judge.

---

## Version 2: long reasoning on Qwen3.8-27B

First committed 2026-11-24. Written 2026-11-20 (criteria A–F, plan) and 2026-11-23 (method, validation rule,
amendment 1) in the research log; the text below is taken from there.

### Why a version 2

The recipe of this repository was developed on tasks whose reasoning is short (hundreds to a few thousand
tokens). On long-reasoning benchmarks (competition mathematics, harder programming problems, graduate-level
multiple choice; replies of tens of thousands of tokens) an adapter trained that way stops far too early and
loses a large amount of accuracy: it learned roughly how long reasoning usually is, not when its own answer is
settled. Version 2 is meant to give one adapter that shortens reasoning at every length without that loss.
The measurements behind this paragraph will be reported in full together with the version-2 results.

### What had been seen when this was written

- The base model (Qwen3.8-27B, no adapter) on the reference sets below and on the short benchmarks.
- The earlier short-task adapter on the same sets (the failure described above).
- A calibration of the base model on new training sources: 962 questions × 2 rollouts, with answers forced at
  up to 12 paragraph boundaries per rollout to see from where the answer is right and stays right.
  Result: of all thinking tokens, 38.0% (mathematics) and 36.9% (code) lie after that point in rollouts that
  end right. The rule for going on was "both at least 20%"; it is met.
- A plumbing test of the whole chain on Qwen3-0.6B with stand-in data (see amendment 1).

Not seen: any result of any version-2 training on the 27B model. The instructions for the first such run (the
pilot below) had been prepared when this file was committed; none of its output had been looked at.

### Success criteria (one adapter, trained from the base model)

Reference sets: AIME 2026, HMMT February 2026, HMMT November 2025, GPQA-Diamond, LiveCodeBench v6, MMLU-Pro
(1,000 questions), IFBench. Temperature 1.0, top-p 0.95, top-k 20, up to 253,952 generated tokens, 4 samples per
question (MMLU-Pro 1).

- **A.** Mean over the seven sets of the reduction in mean thinking tokens: at least 30%.
- **B.** Mean accuracy change over the seven sets: at least −1.5 pp.
- **C.** No single set worse than −4 pp.
- **D.** The four short benchmarks of this repository, two full runs: at least 40% of tokens saved and at least
  −1.5 pp on the two-run mean.
- **E.** Accuracy by length: questions bucketed by the base model's median thinking (< 0.5k, 0.5–2k, 2–8k,
  8–32k, > 32k tokens): change of at least −2 pp in every bucket.
- **F.** The share of replies with fewer than 20 thinking tokens does not rise against the base model.

Full success = A–F. Lower level = A at least 20% with B–F. Anything else is reported as not met, with the
numbers. The reference sets are opened once for the final supervised adapter and, if an RL stage follows, once
more for its adapter; no other adapter is run on them.

My guess before any data: full success 35–45%, at least the lower level 65–75%.

Known gap, declared now: criterion E was meant to include the short benchmarks measured without their token
cap. The evaluation chain does not do that yet; if it still does not at the end, E is reported on the reference
sets and the validation questions only, and named as a gap.

For orientation only, not a criterion: the vendor's own efficient variant of the same base model
(ThinkingCap-Qwen3.8-27B, a full-weight fine-tune) reports, on these seven sets, a mean thinking reduction of
35.7% at −1.25 pp (my arithmetic from its published table).

### Method (fixed before any training)

Definitions. A rollout is *usable* when it closed its thinking and two answers forced at its own end are both
right. Its *settled point* is the earliest read-out boundary from which every later one is right twice.

Two training objectives compete in a pilot:

- **trace** — the earlier recipe on long data: the model's own thinking up to the settled point, `</think>`,
  and the shortest of four answers sampled there that passes the strict grader. A usable rollout that settles
  only at its own end is kept whole. Cross-entropy on the completion.
- **decision** — every base rollout whole; only the decision to end the thinking is trained: −log p(`</think>`)
  at the paragraph boundaries at or after the settled point, KL divergence to the base model's own
  distribution everywhere else (after Settle, arXiv 2609.38997; the choice of boundaries and weights is mine).

Both: no give-up examples, no fixed thinking budget. LoRA r 16, α 32, dropout 0.05 on the attention and MLP
projections; AdamW, learning rate 1e-4, 5% warm-up then cosine, 2 epochs, 16 sequences per step, gradient clip
1.0, sequences up to 40,000 tokens (trace rows above that are dropped, decision rows cut to their first 40,000
tokens). One setting per objective; nothing is tuned on the 27B model.

Data. Calibration pool (962 questions) for the pilot; for the main training additionally 1,641 new questions
(mathematics 550, code 370, multiple choice 350, instructions with three format constraints 271, function
calling 100), two rollouts each. Sources: DeepMath-103K and HARP (no AIME problems), CodeContests (Codeforces
problems with a rating, checked against a reference solution), MedQA and easy science multiple choice, Dolly
instructions with own constraints (none of the emoji type, which IFBench uses), Glaive function calling.
Every question is filtered for 8-gram overlap with the reference sets and the short benchmarks. Planned
deviation from the first plan: no new constraint types were built; the calibration showed the existing
three-constraint prompts are not saturated (62% base accuracy).

### Validation measure and selection rule

300 validation questions (60 per domain, disjoint from all training questions), 4 rollouts per question for the
base model and for every adapter, temperature 1.0, up to 65,536 tokens.

- Accuracy = the strict grade; a reply that runs into the cap is wrong.
- Per domain: accuracy change in pp, and saving = 1 − mean thinking tokens / the base model's mean thinking
  tokens. Overall = unweighted mean over the five domains, for both.
- Length buckets by the base model's mean thinking per question, all domains together: < 2k, 2–8k, 8–32k,
  > 32k. A bucket with fewer than 20 questions joins the next shorter one. Bucket change = mean over its
  questions.

**Rule: an adapter passes when the overall change is at least −1.0 pp and every bucket is at least −3.0 pp.**
Point estimates decide; bootstrap intervals are reported next to them.

- Pilot: both objectives are trained on the calibration data. The winner is the passing objective with the
  larger overall saving. **If neither passes, the work stops there and that is reported.**
- Main training: the winner, on calibration + new data.
- **The reference sets are opened only if the main adapter passes the same rule.** Otherwise they stay closed
  and the validation result is the result.
- An RL stage (reward per question, relative to the base model's length on the same question, only for right
  answers) is decided after the supervised result and will be registered here before it runs.

### Amendment 1 (2026-11-23, before any 27B training)

Made after the plumbing test on Qwen3-0.6B with stand-in data, which is not one of the evaluation sets.

The decision objective as first written (one KL mean over all non-stop positions) let the small model stop at
the first paragraph boundary: the "go on" signal at a boundary was one position among thousands, the stop term
a mean over a handful. It is now three terms, each a mean over its own positions: KL at ordinary positions
+ 1.0 × −log p(`</think>`) at stop positions + 4.0 × KL at *hold* positions (boundaries up to the last read-out
that was still wrong in a usable rollout, and every boundary of a rollout that is not usable). Three settings
of that weight were tried on the stand-in (none, 1, 4) and the last was kept; no further tuning.

On the stand-in only the trace objective passed the rule; the decision objective did not in any of the three
settings. The pilot on the 27B model decides between them by the rule above, as written.

### Note on timing (2026-11-25)

The section "What had been seen" says the instructions for the pilot had been prepared when this file was
committed. That was what I knew; it was not the whole picture. The pilot was started on the cluster on
2026-11-24 at 08:58 (cluster clock, CET) by the collaborator who runs the cards. This file was pushed the same
day at 16:16, while the second objective was still training. The comparison against the base model was
computed at 18:06, and I first looked at any output of the run on 2026-11-25.

So the rules above were written before any result existed and were not changed by the run, but **the public
timestamp of this file is about seven hours after the pilot started, not before it.** For the pilot the
pre-registration is therefore self-reported in the same sense as for 1.7B and 4B. Anything registered from
here on is committed before its run starts.

### Outcome of the pilot (2026-11-25)

Run of 2026-11-24, 08:58–18:06, two H200 cards, no error or restart. Every code reply was graded again on a
second machine with identical verdicts. 300 validation questions × 4 rollouts.

| | trace | decision |
| --- | ---: | ---: |
| Overall accuracy change | −4.08 pp [−6.83, −1.42] | −15.92 pp [−18.67, −12.83] |
| Overall saving of thinking tokens | 67.3% [62.9, 70.6] | 62.0% [54.8, 66.7] |
| Bucket < 2k (190 questions) | +3.42 pp | −5.79 pp |
| Bucket 2–8k (47) | −11.70 pp | −18.62 pp |
| Bucket 8–32k (35) | −21.43 pp | −42.86 pp |
| Bucket > 32k (28) | −20.54 pp | −46.43 pp |

**Neither objective passes the rule** (overall at least −1.0 pp and every bucket at least −3.0 pp). As
registered, the work stopped there: no further data were generated, no main training was run, and the reference
sets were not opened. Criteria A–F are not met.

What the adapters do, found after the fact and therefore not evidence for any rule:

- The trace objective learned a typical length per kind of task instead of when its answer is settled. On
  mathematics it thinks for a median of 216, 559 and 725 tokens on questions where the base model needs under
  2k, 2–8k and 8–32k. It saves 67% where the calibration put the attainable saving at 38%.
- Where reasoning is short it holds up: the < 2k bucket gains 3.4 pp at 65% saved.
- The decision objective closes its thinking early and continues reasoning inside the answer (code answers up
  to 23,000 tokens, 15% accuracy). After training it still gave about a 15% chance of stopping at each boundary
  where it should go on, which compounds over tens of boundaries.
- Suspected common cause, not tested: the settled point marks where the base model can still finish the work in
  its answer, which is earlier than where the reasoning is done.

Any continuation is a new plan and will be registered in this file before it runs.

---

## Replication of the pilot on Qwen3-4B

Registered 2026-11-25, before the run. The commit that adds this section is its timestamp; the run is started
only after that commit is public.

### Purpose

The 27B pilot failed in a specific way (an adapter that learns a typical length per kind of task). Searching
for a better method on the 27B model costs a day and many card-hours per attempt. This run asks one question:
**does the same pilot, unchanged, fail the same way on Qwen3-4B?** If it does, 4B becomes the test bed for the
next method and the 27B model is used again only for a method that has passed there. No new method is tried in
this run.

### What had been seen

- Everything listed for version 2 above, and the outcome of the 27B pilot.
- One analysis of the 27B calibration data made after that outcome: in 49% of the mathematics rollouts that
  settle early (code 21%, instructions 45%, multiple choice 85%) the answer is already right twice at the first
  read-out boundary, about the second paragraph. The earlier suspicion, that the base model finishes the work
  in a longer answer, was not supported (forced answers at the settled point are as long as the model's own).
- Qwen3-4B on the short benchmarks and with the short-task recipe (the README's 4B result).

Not seen: Qwen3-4B on any of the long-reasoning pools, with or without an adapter.

### Protocol

The 27B pilot, with the model replaced: the same 962 calibration questions (2 rollouts, forced answers at up to
12 boundaries), the same 300 validation questions (4 rollouts), the same two objectives with the same
hyper-parameters, the same validation measure and rule. Differences, all forced by the model or the machine:

- generation is capped at 32,768 tokens instead of 65,536 (the model's context is 40,960 tokens), so a reply
  that would have been longer counts as capped, i.e. wrong, for the base model and the adapters alike;
- one card (RTX PRO 6000, 96 GB) instead of two;
- Qwen3-4B belongs to the Qwen3 family, the 27B model to a later one; prompt template and tokenizer differ.

### Reading of the result (fixed now)

- **Enough long reasoning to judge:** at least 20 of the 300 validation questions must have a base mean
  thinking of 8,000 tokens or more. If fewer do, these pools do not test long reasoning on this model; that is
  reported and 4B is not used as the test bed without a new, registered set of questions.
- **Failure reproduced:** the trace objective does not pass the rule, and at least one length bucket from
  2,000 tokens up is below −3.0 pp. Then 4B with these pools is the test bed.
- **Failure not reproduced:** the trace objective passes the rule. That is reported as a difference between
  the two models; 4B is then not a test bed for this failure, and no method search is run on it.
- Anything in between (fails only overall, or only in the < 2k bucket) is reported as "fails differently" and
  treated as not reproduced.
- The decision objective is run and reported; it has no part in the verdict.
- My guess before the run: enough long reasoning 80%; failure reproduced, given that, 75%.

### Condition for going back to the 27B model

A new method goes to the 27B model only after, on the 4B test bed, it passes the same rule in every length
bucket and passes a test on reasoning lengths it was not trained on. That test and the method are registered
here before they are run.

---

## Replication of the pilot on Qwen3-0.6B

Registered 2026-11-25, before the run. The commit that adds this section is its timestamp; the run is started
only after that commit is public. It runs at the same time as the 4B replication, and neither result had been
seen when this was written.

### Purpose

The same question as for 4B, asked of the smallest model: **does the unchanged pilot fail the same way on
Qwen3-0.6B?** A 0.6B run is cheap enough to be repeated many times, so if it reproduces the failure it is the
fastest place to try a new method. It is not a substitute for 4B (see the last part of this section).

### What had been seen

Everything listed for the 4B replication above. Qwen3-0.6B on the short benchmarks and with the short-task
recipe (the first study). Not seen: Qwen3-0.6B on any of the long-reasoning pools, with or without an adapter.

### Protocol

Identical to the 4B replication (`chains/long_4b.sh` with `BASE_MODEL=Qwen/Qwen3-0.6B`, `TAG=06b`; the same
questions, cap of 32,768 tokens, objectives, hyper-parameters, measure and rule), run from
`notebooks/long_06b_colab.ipynb` on one GPU with bf16. Two differences, neither meant to change any number:

- program judging may use the fallback sandbox (`SANDBOX=user` in `stopping/code_tasks.py`) if bubblewrap cannot
  run on that machine; it must pass the same self-test and the chain's 24/24 judge check first;
- library versions are those of the 27B environment (vLLM 0.34, Transformers 5.22, PEFT 0.21).

### Reading of the result (fixed now)

- **Enough long reasoning to judge:** at least 20 of the 300 validation questions with a base mean thinking of
  8,000 tokens or more, **and at least 10 of those answered right in at least one of the 4 base rollouts**.
  The second condition is new for 0.6B: a small model may think long on questions it never gets right, and a
  bucket with nothing right cannot lose accuracy. If either fails, these pools do not test long reasoning on
  this model; that is reported and 0.6B is not used as a test bed for this failure.
- **Failure reproduced / not reproduced / fails differently:** exactly as for 4B (trace objective fails the
  rule with a bucket from 2,000 tokens up below −3.0 pp / trace passes / anything in between, treated as not
  reproduced). The decision objective is reported and has no part in the verdict.
- My guess before the run: enough long reasoning 55%; failure reproduced, given that, 70%.

### How 0.6B and 4B are used together

- A method tried on 0.6B goes to 4B before anything else. The condition for the 27B model registered above
  (passes the rule in every bucket and a held-out-length test on 4B) is unchanged; a pass on 0.6B alone never
  counts toward it.
- If 0.6B reproduces the failure and 4B does not, the 0.6B result is reported as a property of the small model,
  and 0.6B is not used to search for a method meant for 27B.

---

## Next method on the test bed: two candidates

Registered 2026-11-26, before any code for either candidate has been run on a model. The commit that adds this
section is its timestamp. When this was written I had not seen a result from either the 4B or the 0.6B
replication.

### When this is run

This runs only on a model where the replication above reads **failure reproduced** (4B or 0.6B). If neither
model reproduces the failure, this section is not run, and that is reported. A model that does reproduce it is
called the *test bed* below. If both do, 0.6B may be used first, to find faults in the code; only the 4B result
counts (see "How 0.6B and 4B are used together").

### The idea both candidates share

The 27B pilot learned a typical length for each kind of task. Both candidates replace the oracle cut with a
training signal that depends on the question itself and is measured on the model's own answers. A question the
model needs long reasoning for should therefore keep it.

- **A. Length reward by difficulty** (after LASER-D, arXiv 2505.15612, Liu et al. 2025). RL in which a short
  right answer earns a bonus only up to a target length. The target is set separately for easy, medium and hard
  questions, from the model's own success rate.
- **B. Online preference pairs per question** (after the online DPO of A. le Moigne, "ThinkingCap", 2026, and
  his public code). The model answers new questions in rounds, and pairs are built only between answers to the
  same question: shorter right over longer right, and right over a shorter wrong one. A brake stops shortening
  for a kind of task that loses accuracy or saves more than its calibrated limit.

Both are my adaptations to long reasoning and to this repository; the differences from the originals are listed
under each candidate. Neither original was tested on reasoning of this length.

### Data (both candidates)

- **Training questions:** the 962 calibration questions (mathematics 250, multiple choice 250, code 233,
  instructions 129, function calling 100). For these, the test bed's base model already has two rollouts and the
  forced read-outs. Before training, one sixth of each domain (42, 42, 39, 21, 16; 160 in all; drawn with seed 0)
  is set apart as the **selection set**. The remaining 802 are the training questions. No other questions are
  added.
- **Validation:** the same 300 questions as the pilot, with 4 rollouts, the same measure and the same rule
  (overall change at least −1.0 pp, every length bucket at least −3.0 pp). They are opened **once per
  candidate**, for the one checkpoint the selection set picked.
- **Token cap:** 32,768 generated tokens for training and validation alike, as in the replication. A capped reply
  counts as wrong.
- **Adapter:** LoRA r 16, α 32, dropout 0.05 on the attention and MLP projections, trained from the base model
  with no supervised stage first.
- **Sampling for training answers:** the validation sampling (temperature 1.0, top-p 0.95, top-k 20).

### Candidate A: length reward by difficulty

- **Training:** GRPO as in `stopping/train_grpo.py`.
  - 16 questions per step, 8 answers each, one on-policy update per batch.
  - Advantage = reward − group mean.
  - Learning rate 1e-5, no KL term.
  - 50 steps; the questions of a step are drawn without replacement from all training questions (seed 0), so
    each is used at most once. Checkpoints every 10 steps.
- **Reward:** +1 right, −0.5 wrong or capped, −1 when no answer can be read. A right answer whose length
  (thinking + answer tokens) is at most the target L_d of its question's difficulty bucket gets +0.5 more. Long
  right answers are not penalised; they only miss the bonus.
- **Difficulty bucket** of a question at a step, from the share of its 8 answers that are right: easy above 2/3,
  medium 1/3 to 2/3, hard below 1/3.
- **Target L_d:** the smallest l in 2,048, 3,072, …, 32,768 such that (share of the bucket's answers not longer
  than l) × c_d ≥ 1, with c_d = 6, 3, 1 for easy, medium, hard. This is the paper's expected-correct-responses
  rule for 8 answers. Before the first update every L_d is 32,768, so no bonus can push length down yet. After
  that, L_d is recomputed every 10 steps.
- **Differences from the paper:**
  - L_d is recomputed from the answers of the last 10 training steps instead of from a separate monitoring set
    (no extra generation).
  - The lower end of the search is 2,048 instead of 4,096 or 8,192.
  - The base model is Qwen3, not an R1 distillation.
  - The tasks cover five domains, not mathematics only.
  - LoRA, not full weights.

### Candidate B: online preference pairs per question

- **Rounds:** 8. The training questions are split (seed 0) into 8 parts of about 100, each with the same domain
  proportions. Each round takes the next part and 8 answers to each question from the current adapter. The
  first round answers with the base model. With about 10 function-calling and 13 instruction questions per round,
  the brake for those two domains is noisy; that is accepted, not tuned.
- **Base statistics per question,** from the two base rollouts of the calibration:
  - p0 = share right;
  - b = mean thinking of the right rollouts (if neither was right, the mean thinking of both).
- **Pairs per question** are built from the current answers only, at most 2 per question:
  - **shorten:** only if at least 2 answers are right and clean (finished, readable) and the share right is at
    least min(p0, 0.75).
    - Chosen = the right answer with the shortest thinking; rejected = the right answer with the longest.
    - The pair is kept only if the rejected answer thinks at least 1.3 times as long.
    - The chosen answer must think at least 0.4 × b.
  - **right over shorter wrong:** only if some answers are right and some wrong.
    - Rejected = the wrong answer with the shortest thinking.
    - Chosen = the shortest right answer that thinks at least as long as the rejected one. If no right answer
      thinks that long, chosen = the longest right answer.
- **Brake per domain,** measured on the round's own questions against their base statistics:
  - A domain is held for the next round when its saving of thinking tokens reaches its cap, or when its accuracy
    change is −3.0 pp or worse.
  - A held domain gets no shorten pairs; right-over-wrong pairs are still built.
  - The cap per domain is the share of thinking after the settled point in the test bed's own calibration
    (rollouts that end right). It is computed by `stopping/readouts.py --report` before training.
- **Long brake:** if the round's questions with base thinking of 8,000 tokens or more lose 3.0 pp or more, no
  shorten pairs are built in the next round for questions with base thinking of 2,000 tokens or more.
- **DPO settings:** β 0.1; reference = the base model (adapter off); learning rate 1.4e-5 with 2 warm-up steps;
  16 pairs per step; each pair seen once; gradient clip 1.0; the same adapter continued across rounds, with no
  merging.
- **Differences from the original:**
  - Fewer, longer rounds.
  - Base statistics come from 2 rollouts per question, not 8.
  - No loop, format or counting pairs.
  - The right-over-wrong pair always rejects the shortest wrong answer.
  - The long brake is new.
  - The caps come from the calibration, not from earlier test results.
  - The kinds of task are the five domains here.

### Choosing a checkpoint and a winner

- **Checkpoints judged on the selection set:** 4 rollouts per question, the same measure. Length buckets use the
  base's mean thinking from its two calibration rollouts. Candidate A is judged after steps 20, 30, 40 and 50;
  candidate B after rounds 2, 4, 6 and 8.
- **Each candidate's checkpoint** is the one that passes the rule on the selection set with the largest overall
  saving. **If none passes, that candidate fails, and its validation is not run.**
- **Validation:** the chosen checkpoint is run once on the validation questions. A candidate **passes** if it
  passes the rule there. If both pass, the winner is the one with the larger overall saving.
- **No tuning after this commit:** nothing in either candidate is tuned after it. A fault found in the code (a
  crash, a wrong grade) is fixed and noted. Any change of a number or rule above is added here as a dated
  amendment before the run it affects.

### Held-out lengths (the condition for 27B registered above)

This applies only to a candidate that passes. It is trained again, unchanged, on the training questions whose
base mean thinking is below 8,000 tokens, and its checkpoint is chosen by the selection set in the same way.

It passes the held-out test if, on the validation questions, the rule holds and both buckets from 8,000 tokens up
(or the one bucket they merge into) are at least −3.0 pp. Only a candidate that passes this goes to the 27B
model, under a new registration.

### My guess before any run

Given a test bed:
- A passes 30%;
- B passes 35%;
- at least one passes 50%;
- a candidate that passes also passes the held-out lengths 50%.

---

## Outcome of the replication on Qwen3-4B (2026-11-29)

The run took place on 2026-11-26 from 11:05 to 2026-11-27 at 08:46 (CET), on one card. It had no error and no
restart. It started after the replication section above was public.

Every code reply was graded again on a second machine, and every verdict matched. The validation used 300
questions × 4 rollouts with a cap of 32,768 tokens. No question had a base mean thinking above 32k, so the > 32k
bucket is empty and is not reported.

| | trace | decision |
| --- | ---: | ---: |
| Overall accuracy change | −3.17 pp [−5.33, −1.00] | −17.08 pp [−19.67, −14.42] |
| Overall saving of thinking tokens | 42.6% [38.7, 46.2] | 47.5% [44.0, 50.8] |
| Bucket < 2k (174 questions) | −2.01 pp | −6.32 pp |
| Bucket 2–8k (52) | −8.65 pp | −40.38 pp |
| Bucket 8–32k (74) | −2.03 pp | −26.01 pp |

**Reading, as registered:**

- **Enough long reasoning:** yes. 74 validation questions have a base mean thinking of 8,000 tokens or more; at
  least 20 were needed.
- **Failure reproduced:** the trace objective does not pass the rule, and the 2–8k bucket is below −3.0 pp. Qwen3-4B
  with these pools is therefore the test bed.
- The decision objective fails as well (all buckets). It has no part in the verdict.

**What differs from 27B.** This was found after the fact, so it is not evidence for any rule.

- The 27B adapter thought for about the same short length on mathematics, whatever the question needed. The 4B
  adapter cuts its mathematical thinking to about half at every length instead. The median ratio to the base is
  0.50 on questions where the base needs 2–8k tokens and 0.49 where it needs 8–32k. Accuracy falls from 96.9% to
  90.6% and from 78.7% to 67.6% in those groups.
- Code is hardly shortened (ratio 0.94 where the base needs 8–32k) and holds its accuracy. That is why the 8–32k
  bucket loses only 2 pp overall.
- The loss is in mathematics, from 2,000 tokens up.
- As on 27B, the adapter saves more than the calibration says is attainable: 42.6% against 33.8% of thinking that
  lies after the settled point.

So 4B reproduces "fails the rule on longer questions, mainly in mathematics", not literally "learns one length per
kind of task". The two candidates registered above are kept unchanged. The mathematics results will show most
about them.

**Timing of the candidates' section.** It was pushed on 2026-11-26 at 12:32, about 1.5 h after this run had
started and about 20 h before it ended. No output of the run existed or had been seen at that time, and that
section does not judge this run.

The Qwen3-0.6B replication has not reported yet.

### Amendment 1 to the two candidates (2026-11-29, before any run on the test bed)

Written while implementing the candidates (`stopping/online_common.py`, `stopping/train_laser.py`,
`stopping/train_online_dpo.py`, `chains/online_4b.sh`) and after a plumbing test on Qwen3-0.6B with stand-in
questions. The stand-in is not one of the evaluation sets, and its numbers were not used to choose anything. No
number registered above changes. The points below settle questions the text left open.

- **Base data.** The selection set is compared with the base model's two calibration rollouts of the same
  questions. The validation questions are compared with the base rollouts of the 4B replication, which are not
  generated again.
- **Readable (A).** An answer that reached its end is unreadable when its thinking never closed, or when the part
  after the thinking lacks what the grader reads: a `\boxed{}` in mathematics, a code block in code, a
  "Final answer" line in multiple choice. A capped answer is wrong (−0.5), never unreadable. Length for the bonus
  = all generated tokens.
- **Targets (A).** "The answers of the last 10 training steps" means the answers of the step just finished and of
  the 9 before it. A bucket with no answers in that window keeps its target.
- **When the brake applies (B).** The brake measured on the answers of a round applies to the pairs built from
  those same answers, that is, to the next update. Those answers come from the model that update will change.
  Round 1 (base model answers) is measured in the same way.
- **Shorten pair (B).** Chosen = the shortest right clean answer among those that think at least 0.4 × b. If no
  answer meets that, or the chosen one is also the longest, no shorten pair is built.
- **Warm-up (B).** The 2 warm-up steps are at the start of the run, not of every round. The optimizer is kept
  across rounds.
- **Held-out lengths.** This stage runs for every candidate that passes, not only the winner. In candidate A, when
  the training questions below 8,000 tokens run out before step 50, the order starts again, reshuffled; in B the
  8 rounds are smaller.
- **Machine.** The generation engine and the trained model share one card (0.45 of its memory for the engine).
  With two cards, each candidate gets its own card.
- **Known weakness, not changed.** p0 comes from two base rollouts per question. A domain of 10–30 questions in one
  round therefore measures its accuracy change with a standard error of several points. So the −3.0 pp brake
  (and the long brake) will sometimes hold a domain by chance, in every domain, not only the two small ones named
  above. That is accepted as registered; it makes candidate B more cautious, not less.

### Amendment 2: machine settings for one H200 (2026-12-05, before any run on the test bed)

The run will use one H200 (141 GiB), so the two candidates run one after the other. Amendment 1 gave the engine
0.45 of the card. On a card this size that leaves most of the memory unused: one training sequence of 34,000
tokens needs about 31 GiB (measured on Qwen3-4B at 1k–8k tokens, 0.52 GiB per 1,000 tokens, extrapolated).
The engine therefore gets 0.70 of a card with at least 130 GiB (0.55 from 90 GiB, 0.45 below), and up to 256
answers are generated at once instead of 128. These settings change only how fast the answers come. They do not
change which questions, how many answers, the sampling, the rewards, the pairs, the updates or the rule. The
training logs now record the trainer's peak memory.

---

## Does Settle hold on long reasoning? (Qwen3-4B)

Written 2026-12-30, before any run described here. A draft was public first (commit f13c20b); the commit that
completes this paragraph is the timestamp, and the first job starts only after it is public. The text and the guesses at its end were drafted with Claude (Opus 5.6).

### Purpose

Our `decision` objective was modelled on Settle (arXiv 2609.38997) but differs from it: it averages the loss over
positions where Settle sums it, it has no explicit "go on" term, and it labels a stable wrong answer "go on" where
Settle labels it "stop". Its failure therefore says nothing certain about Settle. This study asks one question:

**Does Settle's own objective, trained on questions that need fewer than 8,000 tokens, still shorten questions that
need 8,000 to 32,000 without losing accuracy?**

Settle's authors already show that its stop score is not only a clock: at equal token counts it separates settled
from unsettled prefixes with an AUROC of 0.81 (elapsed time: 0.50), and among prefixes
of 8,192 to 16,384 tokens, beyond the training length, it still reaches 0.68 [0.57, 0.78] (elapsed time again 0.50). That is on MATH-500, and each pair compares two different traces without
controlling for the question. I found no result by length on questions that need long reasoning themselves, none for
Settle trained on code, and none that compares prefixes of the same question.

### Place among the registered plans

- Candidates A and B are put on hold. They have not been run, and their text is not changed.
- The rule for passing (−1.0 pp overall, −3.0 pp in every bucket) and the condition for going back to the 27B model
  are not changed. **No verdict below opens the 27B model, the 300 validation questions or the reference sets.**
- The 300 validation questions have now judged two rounds of adapters. They are not used here.

### What had been seen

- Everything listed in the sections above, including both pilot outcomes on 27B and 4B.
- The published results of Settle, SkipStop, ConfSFT, StratEdit and "Delivered Sooner" (arXiv 2612.01699).
- A simulation of the verdicts below, with assumed spreads and no model output.
- I have started no run since amendment 2 and know of no new result from the test bed, of no run of candidate A or B, and of no
  result of the 0.6B replication. I had not checked this with everyone who can start jobs when this was written. No such result
  was used in designing this study.

Not seen: any adapter trained with Settle's objective by us, and any model on the new test questions.

### Step 0: checks before training (no verdict on the method)

1. **Where the model closes.** On the base model's existing calibration rollouts: the token before each natural
   `</think>`, tabulated. Reported only.
2. **Form of the forced answer.** At 500 paragraph ends of base chains, the short read-out is taken twice: after the
   paragraph end as it stands, and with its final double newline replaced by the single newline the model itself
   writes before `</think>`. The form that agrees more often with the chain's own final answer is used everywhere
   below. If they differ by less than 2 points, the single newline is used. Reference answers play no part.
3. **Replication of Settle.** Their setting: 50 mathematics questions of intermediate difficulty (base right in
   25–75% of 20 rollouts), 20 rollouts each cut at 8,192 tokens, one seed. Test: MATH-500, 4 rollouts, temperature
   0.6, top-p 0.95, cap 16,384. They report 39.9% fewer tokens and −0.50 pp in forced accuracy.
   **Passes** at 30–50% fewer tokens and at least −2.0 pp. The questions come from our pools, not from theirs.
   If it fails, the code is searched for faults; at most two repeats, each noted here. If none passes, the main study
   is not run, and that is reported.

### Data

- **Training:** 500 questions, 2 rollouts each at temperature 1.0: mathematics 250, code 125, multiple choice 125.
  Only questions whose two rollouts both close and stay below 8,192 tokens.
- **Test:** 240 new questions, disjoint from every question used so far:

  | Base thinking | Mathematics | Code | Multiple choice | Total |
  | --- | ---: | ---: | ---: | ---: |
  | < 2k | 20 | 20 | 20 | 60 |
  | 2–8k | 20 | 20 | 20 | 60 |
  | **8–32k** | 48 | 48 | 24 | **120** |

- **Choice of test questions.** Candidates from the same pools in one fixed random order, 2 screening rollouts each. The
  bucket is the mean thinking of these two. A question is kept if at least one of them is right. Screening rollouts are
  used for nothing else. At most 1,500 candidates. Long multiple-choice places that stay empty are split between
  mathematics and code. With fewer than 100 long questions the study stops and that is reported.
- **Filter:** 8-gram overlap with the reference sets, the short benchmarks, all earlier questions, MATH-500 and AIME
  2000–2023 (ConfSFT's training data).
- The SHA-256 of the training and test lists is added here before the first training run.
- **Not covered:** instructions and function calling (a short read-out does not define a settled answer there), and
  anything above 32k tokens (this model's context is 40,960).

### Labels

Settle's rule. At up to 40 boundaries of a chain (paragraph ends, and sentence ends before "Wait", "But", "Alternatively",
"Let me", "Hmm"; first after 32 tokens, at least 16 apart) an answer is forced. A boundary says **stop** if its answer
and all later ones equal the answer forced at the chain's own end, otherwise **go on**. Right or wrong plays no part.

- **Mathematics, multiple choice:** greedy, at most 16 tokens; equal by the grader's comparison, or the same letter.
- **Code:** at most 12 boundaries, a greedy program of at most 2,048 tokens; equal if it passes exactly the same tests.

Reported, with no part in the verdict: the accuracy of a fresh full answer at the first "stop" boundary against the
chain's own answer, by domain and length.

### Arms

| Arm | What it is |
| --- | --- |
| Base | Qwen3-4B, 16 rollouts per test question |
| **STATE** | Settle's objective on our training data, seeds 0, 1, 2; 8 rollouts each |
| ConfSFT | the released ConfSFT-Qwen3-4B, not trained by us; 8 rollouts |
| Fixed cap | base rollouts cut at a budget and made to answer (at most 2,048 tokens); no training |

- **STATE:** stop weight 0.10, KL weight 0.20 (base to student), both summed over their positions; boundaries left out of
  the KL. LoRA r 32, α 64, no dropout, on the attention projections. AdamW, learning rate 3e-4, no weight decay, gradient clip
  1.0, one chain per pass, 8 accumulated, 3 epochs (375 updates). The last checkpoint is used. Nothing is tuned.
- **Differences from the paper:** 500 questions × 2 instead of 50 × 20; code and multiple choice as well; only chains that
  close; test at temperature 1.0 and cap 32,768, as in our earlier runs.
- **Fixed cap:** one budget per bucket, set so that its mean number of generated tokens equals STATE's in that bucket. This
  favours the cap, because it is told the bucket.

### Measures

- **Accuracy change:** mean over questions of (adapter − base), strict grade. A capped answer is wrong. For STATE the
  three seeds are averaged within a question first.
- **Saving:** 1 − mean generated tokens / the base's, **thinking and answer together**.
- **Same-question stop signal:** on base chains of the long test questions, pairs of boundaries from two different rollouts of
  the *same* question, both 8,192–32,768 tokens deep and at most 256 tokens apart, one settled and one not. AUROC of
  log p(`</think>`), every question weighted equally. A clock alone gives about 0.50.
- **Intervals:** bootstrap over questions, 10,000 draws, 95% two-sided.

### Verdict (fixed now; 8–32k bucket, STATE)

Checked in this order:

1. **COLLAPSES:** accuracy change at or below −5.0 pp and its interval entirely below 0.
2. **HOLDS:** the lower end of the interval is above −5.0 pp, the saving is at least 10%, and accuracy is higher than the fixed cap's
   with an interval above 0.
3. **SAFE, NO GAIN:** the lower end is above −5.0 pp, but the saving is below 10% or the cap is not beaten.
4. **UNDECIDED:** anything else.

If undecided, 120 more long questions are drawn by the same procedure and the verdict is read once more on all 240. There is no
third look. It is then final, even if it is still undecided.

| Verdict | What follows |
| --- | --- |
| HOLDS | STATE becomes the starting point for the method search on 4B |
| COLLAPSES | true labels against shuffled labels and a trained clock, to find out why; registered separately first |
| SAFE, NO GAIN | stop training alone is not the main method on long questions; shorter text is tried next |
| UNDECIDED | reported as such; no method is chosen on this result |

**What HOLDS does not mean.** It rules out a loss of 5 points, not of 3. By the simulation an adapter that truly loses 3 points
is called HOLDS on accuracy in 22–38% of cases at the first look and 42–65% after the second. A harmless one gets there in 82–98% at the
first look; one that truly loses 5 points in 3%, and in 5–6% after the second. The −3.0 pp rule remains a later, separate test.

**Secondary, not part of the verdict:** the same-question signal (called present if its interval lies above 0.50), the two shorter
buckets, single domains, ConfSFT, single seeds, second `</think>`, share of capped answers. Results by domain are
exploratory: 48 questions cannot show a change of a few points.

### Cost

About 41 H200-hours by the job list in `chains/settle.py` (an earlier estimate was 70), and about 18 more if the extension is
needed. These are estimates from a speed model, not measurements; repeats of the replication are not included.

### Details fixed while writing the code (before any run)

- Training rollouts use top-p 1.0, as in Settle; test and screening rollouts top-p 0.95, top-k 20, as in our earlier runs. Screening
  has its own random seeds, so that its replies cannot return in the base arm.
- Learning rate: rises over the first tenth of the updates, then falls linearly, as in Settle. Chains are cut at 8,192 tokens, prompt included.
- Forced answers start with `**Final Answer**` and an open box (mathematics), `Final answer:` (multiple choice) or an open Python
  code block (code).
- A program that runs out of time on three tests counts as failing the rest.
- Replication: a question gets 6 rollouts first, and the other 14 only if these are neither all right nor all wrong.
- Candidates: 500 per domain. Empty long multiple-choice places: an odd one goes to mathematics.
- Same-question signal: rollouts 1 to 8 of the base arm, at most 40 boundaries per chain (code 12). Fixed cap: all 16 base rollouts.
- The fixed cap's budget limits the thinking; a chain whose thinking ends earlier keeps its own answer.

### Guesses before any run

| Quantity | Guess | Range I would not be surprised by |
| --- | ---: | --- |
| At least 90% of natural closings follow a single newline | 85% likely | |
| The two read-out forms differ by 2 points or more | 40% likely | |
| Replication passes within the three attempts | 80% likely | |
| Replication: saving on MATH-500 | 37% | 28 to 46% |
| STATE, < 2k: saving / accuracy | 35% / −0.5 pp | 20 to 50% / −3 to +2 |
| STATE, 2–8k: saving / accuracy | 32% / −2 pp | 18 to 45% / −6 to +1 |
| **STATE, 8–32k: saving** | **22%** | 8 to 38% |
| **STATE, 8–32k: accuracy** | **−3 pp** | −8 to +1 |
| STATE, 8–32k: saving in mathematics / code / multiple choice | 30 / 12 / 18% | |
| Fixed cap at the same tokens, 8–32k: accuracy | −12 pp | −20 to −5 |
| Same-question signal at 8–32k tokens | 0.62 | 0.53 to 0.70 |
| ConfSFT, 8–32k: saving / accuracy | 12% / −1 pp | 3 to 22% / −4 to +2 |

| Final verdict | Probability |
| --- | ---: |
| HOLDS | 40% |
| COLLAPSES | 25% |
| SAFE, NO GAIN | 12% |
| UNDECIDED | 23% |

Why not more optimistic: Settle loses 2.6 points on AMC23 and 3.7 on Minerva, saves only 13% on GPQA-Diamond, and its signal weakens
with depth. Its gain of 3.8 points on OlympiadBench was measured with a cap of 16,384 tokens and may partly come from fewer capped
answers; with 32,768 that help should be smaller. Why not more pessimistic: the signal does reach beyond the training length, and the known
faults of our `decision` loss are not in this one.

### Amendment 1 (2026-12-30, before any run)

An independent audit of commit f13c20b by another language model found faults in the code and in this text. No job of the study had
been started. Everything below replaces the corresponding passage above; the text above is left as it was. The audit read the
loss, its signs, sums, positions, the training settings and the labels' rule against the paper and found them right. The correction and
this amendment were drafted with Claude (Opus 5.6).

**What the text above said wrongly**

- *Settle's AUROC of 0.81 (and 0.68 at 8,192–16,384 tokens) was called a separation of "settled from unsettled" prefixes.* It is not:
  the paper scores there whether the answer is **correct** now and at every later boundary. Its training label, and the signal registered
  here, is **agreement** with the chain's own last answer, right or wrong. The value of 0.50 for elapsed time beyond the training length comes from
  a predictor held constant there; it does not show that no function of length does better.
- *"A clock alone gives about 0.50."* Not at a distance of up to 256 tokens: a later boundary is more often a settled one.
- *The question.* The answer will hold for long questions that the base model solves at least once in two tries, in the three domains it is trained on.
  It is a test over length. It says nothing about new domains, and not that long questions in general are safe.
- *The replication* is approximate: their selection rule for "intermediate difficulty" is not published in full, and ours drops a question after six
  replies that are all right or all wrong (17.8% of the questions with a true rate of 25%).

**Verdict (8–32k bucket, STATE)**

There may be two looks, so both use 97.06% intervals (Pocock's bound, 5% together); 95% intervals are shown beside them. Three readings:

| Reading | | | otherwise |
| --- | --- | --- | --- |
| Accuracy | SAFE: lower end above −5.0 pp | HARMFUL: −5.0 pp or worse, interval below 0 | UNCLEAR |
| Saving | ENOUGH: lower end at least 10% | TOO LITTLE: upper end below 10% | UNCLEAR |
| Against the two fixed caps | BETTER: lower end above 0 for both | NO BETTER: upper end below +2.0 pp for one | UNCLEAR |

1. **COLLAPSES:** HARMFUL.
2. **HOLDS WITHIN 5 POINTS:** SAFE, ENOUGH and BETTER. (It was called HOLDS. If the interval lies below 0, the report says that accuracy *is* lower.)
3. **SAFE, NO GAIN:** SAFE, and TOO LITTLE or NO BETTER. Not knowing is no longer enough for it.
4. **UNDECIDED:** anything else. Second look as before, but only with at least 100 new long questions; with fewer there is none, and UNDECIDED is final.

The margin of 5 points stays. A margin of 1 or 3 points could not be shown with 240 questions; that needs a larger set and is the later, separate test.
`stopping/settle_power.py` (assumptions in its head, none of them measured) gives for the accuracy reading:

| True change | Spread between questions | First look: safe | harmful | In the end: safe | harmful |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 5 / 20 pp | 94 / 59% | 0 / 1% | 100 / 92% | 0 / 1% |
| −1 | 5 / 20 pp | 77 / 41% | 0 / 2% | 98 / 73% | 0 / 2% |
| −3 | 5 / 20 pp | 27 / 12% | 6 / 15% | 53 / 24% | 7 / 18% |
| −5 | 5 / 20 pp | 1 / 1% | 52 / 51% | 3 / 3% | 65 / 63% |
| −8 | 5 / 20 pp | 0 / 0% | 99 / 93% | 0 / 0% | 100 / 99% |

It replaces the figures under "What HOLDS does not mean", whose simulation was not in the repository.

**Same-question stop signal**

Reported for both meanings of "settled" (agreement; correct from here on), at most 0, 32, 64, 128 and 256 tokens apart, with the number of
questions that have a pair. On the same pairs: the base model, a **clock** (depth itself) and a **length curve** (the share of settled boundaries at that depth in
the other questions). *Present* now means: at most 32 tokens apart, agreement, STATE is above each of the three with a 95% interval above 0. Still no part of the verdict.

**Arms**

- **Fixed cap.** The search for the budget was wrong (the mean number of tokens does not simply rise with the budget) and could leave the cap with fewer tokens than STATE. Every
  budget is now looked at and measured until the mean is within 1%; more than 2% off in the long bucket means no verdict. Answers may take 4,096 tokens, not 2,048.
- **Fixed cap at a paragraph**, new: cut at the last paragraph end before its own budget. STATE has to beat both caps.
- **Side arms on the 120 long questions, 4 replies each, no part in the verdict:** STATE with **stop weight 0.025** (one seed) and the **base asked to think briefly**.
  Settle's own calibration on harder problems (their table 24) has the weight used here, 0.10, last: 80.47% forced accuracy against 85.55% for the base and 84.57% for 0.025, which they chose.
  **If STATE collapses, that is a result about weight 0.10.** It is no result about Settle in general, least of all when the weaker weight does not collapse.

**Questions**

- The bucket limit is 8,192 instead of 8,000 tokens, the length training chains are cut at. "8–32k" is 8,192 to 32,768, the cap; nothing can lie above it.
- **Left-out questions.** Of the long questions the base missed in both screening replies, the first 8 per domain are measured too (4 replies per arm), apart from the verdict, and an
  estimate for all long questions is given, weighted by how often each kind was met. Length is checked again on the base's second eight replies, which had no say in the choice.
- **Earlier questions.** A list of twelve files (`FORBIDDEN` in `stopping/settle_lists.py`), the 300 validation questions among them, must be there; a missing one stops the study. Any
  exception will be written here. Their SHA-256 are kept, and the final lists are checked once more before training.
- **Empty places** of the list are filled as long as candidates are left. After that a gap is printed with the verdict; with fewer than 100 long questions the study stops, as before.
- **Without the earlier calibration replies**, the two checks before training use 60 new questions per domain with one reply each. The output says which it was. The choice of the forced form needs all
  500 places and leaves programs out.
- The lists' SHA-256 must be in this file *as pushed*. They come before the first training run of the study; the replication, whose questions are no test questions, trains earlier.

**Labels**

- A program that passes no test counts as no answer and equals nothing, like an empty box. Before, two different broken programs were "the same answer" and taught the model to stop.
- **New gate before training:** a fresh full answer at the first "stop" against the chain's own answer, on the training chains, only where there is an early stop. A domain at −5.0 pp or worse with a
  95% interval below 0 stops the study, and that is reported. The earlier code counted chains without any early stop as if nothing had been lost.
- Reported: chains without an early stop, stop labels in chains that end wrong, answers cut off, programs passing no test.

**Grading**

- A program that got no verdict because the *machine* failed is never wrong: it runs again alone beside known-right programs, and if those fail too, everything stops. Programs that break the judge by themselves count as wrong and are counted.
- A right reply closes its thinking exactly once, in all three domains.
- Corrected in the shared graders: `.5` equalled `5`; `nan` equalled any number; whole numbers were compared with a tolerance. Earlier results in this file were graded before this and are not regraded.

**Running**

Fixed before the first run: ConfSFT was loaded with a tokenizer revision that does not exist; "go on" had no gradient where p(`</think>`) rounds to 1; training now refuses incomplete chains or labels; every result
carries a fingerprint of its inputs and code, and results of another version are refused unless a reason is given, which is printed with the verdict; at most three attempts at the replication, each in its own
files, are enforced; the base model's commit is fixed (1cfa9a7208912126459214e8b04321603b3df60c); nothing but the downloads may use the network.

**Kept, against the audit's advice or beside it**

- *Stop weight 0.10 as the main arm.* The question is about the published configuration. The weaker weight is measured beside it.
- *The rule "right at least once in two".* On questions the base never solves an accuracy loss cannot be seen. They are measured apart instead.
- *Three seeds.* The interval is over questions; one with the seeds drawn anew is shown as well.
- *Boundaries before "Wait" and the like are found with the text that follows*, as in Settle. *The last newline before the forced answer may be rewritten*; the check of the two forms measures what that does.
- *No separate smaller pilot.* The replication, the label gate and the stages already stop the study before its expensive part.
- ConfSFT, the side arms and the signal are measured at the first look only.

**Cost:** about 48 H200-hours (was 41) for the new arms and controls, about 19 more for a second look. Still estimates.

**Tests:** the parts that need no model were run once on a laptop. The full test file and the smoke run have **not** been run on this version; both have to pass before the first real job.

**Guesses, new or changed**

| Quantity | Guess |
| --- | ---: |
| STATE at stop weight 0.025, 8–32k: saving / accuracy | 10% / −1 pp |
| Base asked to be brief, 8–32k: saving / accuracy | 8% / −1 pp |
| Fixed cap at a paragraph, 8–32k: accuracy | −10 pp |
| Signal present, new definition | 55% likely |
| The label gate stops the study | 10% likely |
| HOLDS WITHIN 5 POINTS / COLLAPSES / SAFE, NO GAIN / UNDECIDED | 28 / 27 / 8 / 37% |

### Amendment 2 (2026-12-30, before any run)

One description is added; no arm, rule, number of replies or cost changes.

**Accuracy within a budget.** For the long questions the report also gives the share of replies that are right *and finished* within 1,024, 2,048, 4,096, 8,192, 16,384 and 32,768
tokens (thinking and answer), for the base, STATE, ConfSFT and the side arms, for all domains and for each one, and STATE minus base with 95% intervals. It is counted from the replies
generated anyway; no answer is forced at the budget. The fixed caps are left out, since their budget is set by hand.

The question behind it: does a model trained to stop earlier still gain from thinking long? Training under a token limit is known to cost that
([Budget Internalization](https://arxiv.org/abs/2611.26172)); the measurement is theirs, not new here.

- It has **no part in the verdict**. At 32,768 tokens it *is* the registered accuracy change, not further evidence.
- At a small budget any shorter model looks better. A gain there is not evidence that anything was kept.
- It cannot tell a model that stops early from one that can no longer use more tokens; that needs replies made to go on, which this study does not have.
- Nothing is said about budgets above 32,768 tokens; the model's context is 40,960.
- The domains matter: in the replication above the `trace` adapter lost 2 points at 8–32k overall and 11 in mathematics.

Guess, STATE minus base on the long questions: +6 pp at 8,192 tokens, +2 pp at 16,384, −3 pp at 32,768 (as registered above).

### Amendment 3 (2026-12-30, before any run)

A second audit by the same outside model, of commit b58b75a, found the faults below. Again nothing had been run. Corrected and written with Claude (Opus 5.6). Where this differs from
Amendments 1 and 2 or the text above, this holds.

**Rules that change**

- **Against the caps.** BETTER and NO BETTER could both be true (for one, +1.0 [+0.2, +1.8]), and the code then said BETTER. Now BETTER needs at least **+2.0 pp measured** and a lower end above 0, against
  both caps; NO BETTER stays an upper end below +2.0 pp against one. Both at once is impossible. This makes HOLDS harder.
- **STATE spends more than the base** in the long bucket: no cap can match that, so the 2% rule cannot be met. The reading is then NOT COMPARABLE; HOLDS is impossible and the verdict follows from accuracy and
  saving. (The code did this silently.) Any other gap over 2% still means no verdict.
- **Signal.** PRESENT or NOT SHOWN needs at least 30 questions with a pair and 100 pairs at 32 tokens; fewer is NOT ENOUGH DATA. Every model needs a score at every labelled boundary of that depth. The
  intervals take the length curve as known; that is a limit, not corrected.
- **Label gate.** Only boundaries that training keeps are looked at. A domain with fewer than 20 questions that have an early stop is NOT ENOUGH DATA and stops the study too: it was let through before. The share of
  stop labels that rest on a cut-off answer is reported, and the cost of the first stop without them.
- **All long questions.** The estimate weighted the domains by the questions that happened to be found. It now stands for long questions of these sources in the registered mix, 48 : 48 : 24, within a domain
  weighted by how often screening met solved and unsolved ones, over both looks. It is no estimate for long questions in general.
- **Second look.** With fewer than 100 new long questions the study ends as UNDECIDED; before, that ended in an error.
- **Without the earlier calibration replies** there could be at most 360 of the 500 places for the choice of the forced form, so that way always failed. Now 160 mathematics, 60 code and 160 multiple-choice
  questions are answered once; three places per chain, up to six only if there would be fewer than 500. "Below 2 points" is counted in whole answers.

**Added: may a method be built on STATE?** Apart from the verdict, which averages the domains: `trace` lost 11 points in long mathematics and only 2 overall, because code was hardly shortened. *Yes* needs
HOLDS WITHIN 5 POINTS and, in long mathematics and in long code each, at least −3.0 pp measured and a saving whose 95% interval lies above 0. With 48 questions a domain this is a filter, not a proof.

**How the study runs**

- The tests and the smoke run must have passed on the machine with exactly this code and these libraries; the real stages refuse to start otherwise.
- A finished job's files are fingerprinted, and a later stage stops when one is gone or changed. A grade belongs to its reply and to its question's answer and tests. The versions of the libraries are part of every
  fingerprint. The source datasets themselves are recorded by name and size only.
- A repeat of the replication needs the fault it corrects written here first: with the same questions, seed and code it could only fail again.
- A missing file of earlier questions needs its own line here, and the code checks that it is there and pushed. Questions of fewer than eight words are now compared too.
- Programs are chosen with the judge that later grades them. A time limit is always tried again, also with a single worker. Whole numbers written with a decimal point are compared exactly.
- "Nothing but the downloads may use the network" was too strong. The Hugging Face libraries are switched to offline outside the downloads, model-written programs run in a sandbox without a network, and one job asks the
  git server which commit is public. The operating system is not told to block anything else.
- "A fault of the machine is never a wrong answer" holds for faults that show themselves: a program without a verdict twice, while known-right programs pass, counts as wrong, and these are counted.

**How often each verdict would come out.** `stopping/settle_power.py` now runs the study's own rules over both looks, with a deviation of each training seed common to all questions. It replaces the table
of Amendment 1. Assumed, not measured: saving 22%, STATE 12 points above the caps, unless given.

| True change | Spread | HOLDS WITHIN 5 | SAFE, NO GAIN | COLLAPSES | UNDECIDED |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 5 / 20 pp | 98 / 88% | 0 / 0% | 0 / 1% | 2 / 11% |
| −1 | 5 / 20 pp | 92 / 73% | 0 / 0% | 1 / 4% | 7 / 23% |
| −3 | 5 / 20 pp | 53 / 34% | 0 / 0% | 14 / 20% | 33 / 46% |
| −5 | 5 / 20 pp | 10 / 6% | 0 / 0% | 58 / 58% | 33 / 37% |
| −8 | 5 / 20 pp | 0 / 0% | 0 / 0% | 99 / 96% | 1 / 4% |
| −1, saving 14 / 6% | 5 pp | 88 / 0% | 0 / 88% | 1 / 1% | 10 / 11% |
| −1, caps 4 / 0 points behind | 5 pp | 75 / 1% | 0 / 26% | 1 / 1% | 24 / 73% |

A true loss of exactly 5 points would be called HOLDS in 6 to 10% of studies, more than the 5% the two looks were set for: the intervals do not hold what the choice of three training seeds adds.
So the 5% is approximate. The simulation uses normal intervals, the study a bootstrap.

**Limits that stay**

- A question the base solves 10% of the time gets in with a chance of 19%, one it solves 90% of the time with 99%. The hardest are few, and 24 left-out ones cannot make up for that.
- A cap's budget is set for the whole bucket, so mathematics and code may be cut by different shares. Before the first paragraph end the paragraph cap cuts anywhere. The inserted closing tokens count as spent.
- Two programs that pass the same part of the tests, at least one, count as the same answer. Two answers cut off alike do too; they are counted.
- MATH-500 is used whole. The paper leaves out two questions that overlap with its own training set, which is not ours.
- One more test the audit asked for is left to the smoke run: loading both real models and comparing scores before and after the merge.

**Cost:** 49 H200-hours for the first look (forced programs were counted too low), 19 for a second. Estimates; screening is the least certain part.

**Tests:** on a laptop, without the model and without training: the parts that need neither, seven made-up studies of the registered size with their verdict fixed beforehand, and every job in order with stand-ins. The full
test file, with training, and the smoke run have **not** been run.

**Guesses that change:** the label gate stops the study 12%; HOLDS / COLLAPSES / SAFE, NO GAIN / UNDECIDED 26 / 27 / 8 / 39%; a method may be built on STATE 15%.

### Amendment 4 (2026-12-30, before any run)

A third outside audit, of commit 2b73c50. Again nothing had been run. Corrected and written with Claude (Opus 5.6). Where this differs from the text above, this holds.

**Rules that change**

- **Label gate.** It compared a fresh answer at the first stop with the chain's own answer. That difference also holds what has nothing to do with stopping: other sampling, a limit of 2,048 tokens, and training
  chains chosen for being finished. Now every chain with an early stop gets a second fresh answer, made alike, at its own end, and the cost is the difference of the two. The limits stay: −5.0 pp or worse with
  an interval below 0 stops the study. **This can let labels pass that would have failed before**; the difference to the chains' own answers is still reported. First stops behind the training length limit get no
  fresh answer. A domain without any labelled chain is NOT ENOUGH DATA; before, it was skipped.
- **Screening** has six rounds instead of four. Long multiple-choice places that stay empty go to mathematics and code, but that could happen after the last round, and the study then ended in an error
  although there were candidates. Now multiple choice is finished in the fourth round, and the other two domains have two rounds after it.
- **The fixed cap's budget.** The search could jump between two budgets, one too high and one too low, and never try the right one between them; that would have ended the study without a verdict. It now closes in between
  two such budgets, up to twelve of them. Only token counts are looked at, never accuracy.
- **STATE spends more than the base**, even by 1%, is NOT COMPARABLE. Before, up to 2% more was compared as usual. The tolerance is 2%, not 2.01%.
- **A repeat of the replication** needs a line "Attempt 2: <the fault>, corrected in <commit>" with a commit that exists.
- **Public registration.** The git server must once confirm that it has the commit with the lists. If it cannot be asked, the study does not start; Amendment 3 only wrote that down.

**How the study runs**

- The files that later stages decide by (gate, label check, registration, both looks) are now guarded like the replies, and checked again before every job. Trained weights are hashed whole, not only at both ends.
- The 500 places for the choice of the forced form no longer depend on the order in which replies were finished, and are stored. The same holds for the label gate's intervals.
- A grade also belongs to its reply's token counts and to whether it was finished.
- "Exactly this code" in Amendment 3 was too strong. The tests have to pass with the code, libraries, type of card and driver that are used. The smoke run does too, except that a later change of the report or of the tests
  needs the tests again and no new smoke run. The computer's name is recorded, not compared.
- The report gave too low a share of stop labels that rest on a cut-off answer: a label asks for the same answer at every later boundary, so a cut-off one there counts as well. The labels themselves were right.
- Whole numbers are compared as text whatever their size, also when written with zeros behind a point. A program that the machine lost once and that then ran out of time is tried once more.

**How often each verdict would come out**, corrected: the gap to the caps was set before chances were cut to 0-1, which moved it. This replaces the table of Amendment 3.

| True change | Spread | HOLDS WITHIN 5 | SAFE, NO GAIN | COLLAPSES | UNDECIDED |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 5 / 20 pp | 98 / 89% | 0 / 0% | 0 / 1% | 2 / 10% |
| −1 | 5 / 20 pp | 93 / 73% | 0 / 0% | 1 / 3% | 7 / 23% |
| −3 | 5 / 20 pp | 52 / 31% | 0 / 0% | 14 / 21% | 33 / 48% |
| −5 | 5 / 20 pp | 9 / 5% | 0 / 0% | 57 / 60% | 34 / 35% |
| −8 | 5 / 20 pp | 0 / 0% | 0 / 0% | 98 / 97% | 2 / 3% |
| −1, saving 14 / 6% | 5 pp | 89 / 0% | 0 / 88% | 1 / 1% | 10 / 11% |
| −1, caps 4 / 0 points behind | 5 pp | 68 / 0% | 0 / 49% | 1 / 1% | 31 / 50% |

These are orientation, not a calibration of the rule. A true loss of 5 points is still called HOLDS more often than the intended 5% when questions differ little.

**What HOLDS does not mean.** It can come with a loss that is itself certain, say −3.5 pp [−4.9, −2.1]. The report says so then. HOLDS is no criterion for releasing a model.

**Cost:** still about 49 and 19 H200-hours of work. On a machine with fewer than 12 cores the cards wait for the judge, which adds about 6 to 7 reserved hours to the main stage on two cards.

**Tests:** light ones only, on a laptop, now with each case above that can be checked there. The training tests and the smoke run have **not** been run, and the study does not start without them.

**Guess that changes:** the label gate stops the study 8%.

### Amendment 5 (2026-12-30, no result of the study seen)

Found by a run of the whole chain with a stand-in engine. It touches only the candidates of a second look (stage `more`).

- **Candidates for the second look:** the last check of the second list refuses a question when 15% or more of its 8-grams occur in the first list taken as a whole. The candidates had only been cleared of twins,
  half of the 8-grams shared with one single question. Stock phrases could thus have stopped a second look after its screening was paid for. With real MedQA questions, multiple choice alone would have stopped it in 3 to 6 of 100 draws;
  mathematics and code were not measured. Now candidates over the 15% limit against all first-look candidates of their domain are left out when the candidates are drawn (20 of 500 for MedQA in that measurement).
- The limit itself, the first test list, the training list, and every rule for the verdict are unchanged.
