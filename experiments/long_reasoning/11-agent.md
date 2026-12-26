# 11 · E4 · Reduce cost across an agent episode

[10](10-replication.md) → **Agent pilot** → [12](12-perun.md) · optional RTX 14–32 h

Keep the agent environments on the RTX host. If 10 passes, this pilot can run while Perun handles 27B. If 10 fails, the agent pilot can still run independently. It uses no H200 hours.

**Question** — can routine turns be shortened without more retries or missed verification? Keep this result separate from the single-turn promotion decision. This estimate has the most uncertainty. Time the smoke test before reserving a full day.

## Build the 4B pilot

The [existing benchmark documentation](../../tc_bench/README.md) describes 27B and Terminal-Bench. The 4B development router and test cases need implementation. Do not launch the full benchmark suite as a smoke test.

1. Prepare 20 **non-benchmark**, benign software tasks with deterministic outcome checks, such as fixing a parser, transforming CSV files or repairing a local unit test. Use isolated disposable environments containing no credentials or private mounts. Pin image, task data, tool versions, environment reset procedure and per-episode time and turn limits. Use the RTX host when Docker support is needed.
2. Freeze the same base weights, sampling, agent prompt, tool availability and context handling for all arms. Use seeds 0 and 1 and reset the environment for every episode. Randomize policy order per task and seed. Smoke-test two tasks on a separate development subset.
3. **Full** uses base reasoning throughout. **Uniform** uses the same fixed short budget on every turn, selected on smoke tasks only. **Routed** uses that short budget only for routine inspection or simple successful follow-up. Use full reasoning for the initial plan, novel errors, ambiguous observations, recovery, consequential edits and final verification. After any failed action or repeated observation, revert to full reasoning until a successful check. Log the reason before generation.
4. Keep episode termination under the agent harness. Closing thinking never marks a task complete. Allow a full answer or action after the short budget. Measure 20 × 2 × 3 = 120 episodes. Record environment failures separately, repeat infrastructure failures under a fixed rule and keep model timeouts as failures.

## Analyze

Save `$R/e4/episodes.jsonl` with task, seed, policy, verification outcome, failure type, thinking, answer, probe and input tokens, tool calls, retries, elapsed time and per-turn router decisions. Summarize total tokens and time per episode and per successful task, plus paired task-level intervals. Inspect every previously solved task lost under routing.

**Pilot target** — 5–10% lower mean paid episode tokens, no drop in observed success, no increase in missed verification or timeouts. With 20 tasks this is exploratory. If savings vanish when turns are summed, reject the router. If promising, freeze it for a separately budgeted larger study. Do not use Terminal-Bench tasks for tuning or infer 27B behavior from this pilot.
