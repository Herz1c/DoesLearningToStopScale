# 01 · E0 · Does forced answering distort accuracy?

[Setup](00-setup.md) → **E0** → [E1 on Perun](02-controller.md) and [E2A locally](03-trace-control.md) · RTX 2–4 h · 120 questions, two paths each

**Decision** — choose the reader used to label branches. On 49 long 4B math traces, at least one of four answers always worked, yet only 85.2% of single draws passed. Test answer caps and delimiter reconstruction before spending time training.

## Run now

Restore the variables and virtual environment from 00. Run this in the repository root. Smoke and full outputs are deliberately separate.

```bash
sha256sum -c "$R/inputs.sha256"
python stopping/long_rollouts.py --data "$R/inputs/e0.jsonl" --out "$R/e0/smoke" \
  --limit 2 --samples 2 --max-tokens 32768 --seed 41000 --judge-later
python stopping/readouts.py "$R/e0/smoke" --regrade
test "$(wc -l < "$R/e0/smoke/rollouts.jsonl")" -eq 4
```

Check prompt IDs, token counts, closing tags and code verdicts. If valid, generate the 240 paths.

```bash
python stopping/long_rollouts.py --data "$R/inputs/e0.jsonl" --out "$R/e0/base" \
  --samples 2 --max-tokens 32768 --seed 42000 --wave 40 --judge-later
python stopping/readouts.py "$R/e0/base" --regrade
test "$(wc -l < "$R/e0/base/rollouts.jsonl")" -eq 240
```

## Build before branching

Extend [readouts.py](../../stopping/readouts.py) in a separate experiment module. Reuse [boundary selection and forced IDs](../../stopping/find_stop_points.py) and [grading](../../stopping/grading.py). Current saved verdicts lack the complete branch metadata needed here.

- [ ] At the natural end compare the exact emitted token sequence through the first closing tag and observed whitespace with the current forced construction. Log whether they are identical. Skip the end comparison for unclosed traces and report their count. Keep those paths in full-policy metrics.
- [ ] At the first eligible paragraph after 2,048 tokens compare the current forced close, a close with one trailing newline before the tag, and a short answer instruction before the close. Use one fixed instruction per task. If the path ends first, retain its natural answer. Keep an exact copy of the original prefix for continuations.
- [ ] Draw four times per variant. Use independent deterministic seeds keyed by stage, question, path, cut, variant and draw. Compare current caps of 1,024 math / 2,048 code / 256 choice with 4× those limits, clipped to remaining context and generation budget. Derive short-cap failures from the long draw only when the token prefix and stop semantics match. Mark a clipped branch. For choice, separately test a label-only readout and option-order sensitivity on the smoke set.
- [ ] Store full IDs, prompt and prefix hashes, metadata, stop reason, strict and loose grades, post-close length, repeated tags, raw and wall-clock costs in `$R/e0/branches.jsonl`. Grade code after generation. At most 4,800 primary answer draws before missing cuts. Record the actual count.
- [ ] Compare paired natural-end accuracy, completion and costs by domain. Separate unfinished, malformed and substantively wrong answers. Compare two independent draws of the same construction to quantify noise.

**Pass** — no unexplained token mismatch, functioning judges, and natural-end strict degradation ≤2 pp per domain as a pilot screen. If uncertain, add diagnostic questions from outside the frozen splits. If only a larger answer cap passes, charge its full cost. Exclude an unreliable domain from forced exits and fall back to natural completion there. If all readers fail, stop the branch-dependent work. The original trace baseline in 03 remains available.

Save `$R/e0/reader.json` with chosen construction, caps, fallback domains, hashes and decision. Generate the shared dev base on the RTX using [09 A](09-selection.md). Send it with the [Perun handoff](00-setup.md#5-handoff-from-the-rtx-to-perun). Start [02](02-controller.md) remotely and [03](03-trace-control.md) locally. If E0 needs repair, 03 can start independently.
