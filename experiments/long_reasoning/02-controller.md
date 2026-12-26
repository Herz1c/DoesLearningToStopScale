# 02 · E1 · Predict whether more thinking helps

[01](01-reader.md) → **E1** → [07 · RL control](07-rl-control.md) · **Perun F1, one H200, 4–7 h including dev**

**Hypothesis** — intermediate hidden states predict which attempts will be harmed by an early answer, beyond elapsed time and domain. No adapter update. Use the approved E0 reader.

## Before requesting F1

Complete the [host handoff](00-setup.md) and E0 checks. Build and test the branch wrapper and feature collector first. Run this alongside 03–06 on the RTX. Use the H200 for long rollouts, branch generation, state extraction and the live dev pass. Fit small classifiers on CPU outside the GPU allocation when practical. Save intermediate data after each phase. If using separate jobs, count all of them against the same 7 GPU-hour limit. RTX fallback estimate is 9–15 h.

## Generate the base paths

```bash
test -s "$R/e0/reader.json"
python stopping/long_rollouts.py --data "$R/inputs/e1.jsonl" --out "$R/e1/base" \
  --samples 2 --seed 43000 --max-tokens 32768 --wave 40 --judge-later
python stopping/readouts.py "$R/e1/base" --regrade
test "$(wc -l < "$R/e1/base/rollouts.jsonl")" -eq 600
```

## Build and run the comparison

1. Keep the question groups in [00](00-setup.md) separate. Use the 225 fit, 38 calibration and 37 internal check questions. Collect only features available at the candidate cut. Never provide final length, percent complete, future grades, answer key or hidden test outcomes to the controller.
2. Before decoding, sample two distinct thresholds per trajectory from 1k, 2k, 4k, 8k, 16k and 24k using seed 31415. Take the next paragraph at each threshold. Deduplicate identical cuts. Record naturally ended paths as fallbacks. At most 1,200 cuts. Use a matched random-boundary control on a small diagnostic subset.
3. At each reached cut, fork four immediate answers with the E0 reader. Take the existing continuation plus one independent continuation from the **unchanged** prefix within the original remaining budget. This is up to 4,800 answer draws and 1,200 extra continuations. Compare two continuations for the disagreement floor.
4. Save the frozen state at 50%, 75% and 100% depth, last token and last-32 mean. Use teacher forcing over the prefix only. Start from [entropy scoring](../../entropy_viz/score.py) if available. Add a collector for intermediate states. Log cache and projection costs. Do not retain full vocabulary logits per token.
5. For stop success rate s and continuation rate c, fit separate targets for loss c(1−s), rescue (1−c)s and expected total tokens saved. Their risk difference is c−s. Compare time/domain, lexical cues, entropy, regularized linear hidden-state models and optionally a small MLP. Standardize on fit only. Evaluate calibration, mistakes caught, and feature shuffling within time and domain. Weight questions equally.
6. On calibration compare thresholds of 0.5%, 1%, 2% and 5% predicted loss risk, one versus two consecutive qualifying checks, with positive predicted net savings required. Check at all six fixed thresholds online. Cap costly answer probes at two per request. Preserve the continuation cache and discard rejected probe text. Always run the base normally on unsupported domains. Sparse training cuts do not constitute a complete policy replay.
7. Compare with full base, static answer-reserved budgets, a per-domain budget and elapsed-time-only decisions. Match risk and count every probe. Freeze one policy before the internal check. Run the entire first-exit policy on [common development](09-selection.md) with four draws per question. A controller needs its own generation wrapper exporting the standard rollout schema and additional cost fields.

**Sanity tests** — a never-exit policy must reproduce base behavior at zero probe cost. Permuting answers or changing future tokens must leave a prefix score unchanged. A rejected probe must leave cached continuation inputs unchanged. Measure live wall time separately from replay savings.

**Output** — save branches, feature hashes, fit/calibration/check IDs, model, normalization, thresholds and `$R/e1/policy.json`. Keep the simplest policy satisfying the [screen](README.md) at lowest measured cost. If it cannot beat static budgets, record that and continue to [07](07-rl-control.md) if the RL pair is in scope. Return the frozen policy, cost fields and dev records to the RTX via [09](09-selection.md). The supervised sequence proceeds independently.
