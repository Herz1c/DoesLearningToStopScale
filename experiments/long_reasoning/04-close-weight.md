# 04 · E2B · Equalize supervision on the closing token

[03](03-trace-control.md) → **E2B** → [05](05-conservative-labels.md) · RTX 3–4 h · use the local E2A data and dev base while Perun continues

**Question** — can changing only the close coefficient restore long thinking? In the 4B pilot, cuts below 2k received about 82.6% of the direct math closing weight.

## Build a separate trace-loss option

Modify a new experiment version of [train_long.py](../../stopping/train_long.py), specifically `trace_loss`. Preserve the original default. The existing `--stop-weight` affects the decision objective only.

1. Use exactly `$R/e2/original.jsonl` from 03. After tokenizer, EOS insertion and length filtering, let L be the number of completion targets. Obtain the close ID from the tokenizer. Audit zero/multiple closing tags. Define the first genuine close as the event and leave any other tokens under ordinary CE. For a row without an event leave the original loss unchanged and log it.
2. Compute w = mean(1/L) across retained rows with an event, once for this dataset. Change the per-row loss from sum(CE)/L to sum(CE)/L + (w − 1/L) × CE(first close). Preserve all other coefficients, optimizer scaling and chunk offsets. The target at completion offset j is predicted by the preceding state.
3. Unit-test a short and long toy completion, a close exactly on a chunk boundary, zero/multiple tags, and equal lengths. Verify unchanged non-close gradients at the logit level, equal first-close coefficients, conserved sum of event weights and equality to baseline for constant lengths. Check finite loss and compare chunked gradients to unchunked.
4. Starting from the same base as 03, run with the new option, output `$C/e2b` and log `$R/logs/e2b.log`. Hold data, seed, order, optimizer steps and every hyperparameter fixed. Save w, event counts, coefficient shares and realized hazards by elapsed length.

**Evaluate** — [09](09-selection.md) with `ARM=e2b`. Compare E2B minus E2A at ≥8k and 2–8k, including post-close tokens. If accuracy rises because compression disappears, record the tradeoff. Continue to [05](05-conservative-labels.md) whatever the scientific result.
