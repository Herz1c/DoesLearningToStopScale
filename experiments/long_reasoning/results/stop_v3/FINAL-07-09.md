# Qwen3-4B · experiments 07–09

All eight development evaluations finished by 01:00 CET on 19 December 2026. Each produced 800 graded answers across 200 questions on the KInIT RTX. The eight checkpoint manifests and the aggregate reports passed checksum verification locally and on the RTX.

**No candidate qualified.** Every RL checkpoint improved observed accuracy over the base and spent more paid tokens. The screen required at least 10% savings alongside the accuracy limits. With [01–06](FINAL-01-06.md) also complete, the selection procedure stops here. Confirmation remains sealed. There is no qualifying recipe for restricted replication or 27B scaling.

## What changed

The [step 40 efficiency checkpoint](rl-final/e3b_step40.md) had both the highest observed development accuracy and lowest RL token use. It answered 626/800 correctly (78.25%) versus 605/800 (75.625%) for the base. It gained 53 correct answers and lost 32. The 45 longest questions accounted for 17 of the 21 net gains, with 110/180 correct versus 93/180.

The checkpoint spent 4,246,453 paid tokens versus 4,244,311 for the base. It generated 288 fewer thinking tokens and 2,430 more tokens after thinking. Its 95% paired intervals were +0.250 to +5.125 percentage points for accuracy and −3.833% to +3.798% for savings. These estimates describe a checkpoint chosen after reviewing eight development scores and do not establish a held-out gain.

At the planned step 50 comparison, efficiency RL scored 76.25% and control RL scored 77.00%. The change in savings relative to the common base was +1.52 percentage points in favor of efficiency RL. Both paired intervals include zero. The [training recovery](RL-INTERIM-2026-12-18.md) restored the optimizer and adapter with a fresh dropout seed after step 18.

[All checkpoint scores and step 50 intervals](rl-final/RESULTS.md) · [Raw aggregate counts](rl-final/curve.csv) · [Selection protocol](../../09-selection.md)
