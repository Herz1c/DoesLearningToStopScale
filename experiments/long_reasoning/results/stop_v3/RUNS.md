# stop_v3 execution record

[Results and decisions](REPORT.md) · 15 December 2026 · times in Bratislava (CET, UTC+1)

## Frozen inputs and environment

Qwen/Qwen3-4B model and tokenizer revision `1cfa9a7208912126459214e8b04321603b3df60c`. Repository base `469bab8471f08ffb759deebf52e1c35aac244b00` plus local work. The private run directory `runs/stop_v3` holds `local.patch`, `packages.txt`, `protocol.md`, `extension-04-06.md` and the input, code, training and protocol checksum manifests. Untracked experiment modules are covered by separate manifests. The [hash list](artifacts.sha256) identifies the files used for this report, with paths relative to the repository root. Raw prompts, model outputs, adapters and excluded row IDs remain private.

- The archived calibration pool has 962 questions. Only the 802 training IDs were eligible. The original trace file contains 573 distinct questions. The 160 old selection and 300 old validation questions are excluded from final claims.
- The fresh reader, controller, development and sealed confirmation sets contain 120, 300, 200 and 300 questions. The cleaned pool needed 37 supplemental tool questions. Family checks use source identifiers where available, normalized bodies, code names and tests, and an 8-gram overlap screen. Missing source IDs leave a residual risk of related questions.
- One RTX PRO 6000 Blackwell Server Edition ran the reader, base and supervised arms. The RTX environment used PyTorch 2.11.0, Transformers 4.57.1, PEFT 0.17.1 and vLLM 0.23.0. The controller runs on one Perun H200. Compare close results on common hardware before selection.
- Sampling uses temperature 1, top-p 0.95, top-k 20, min-p 0, at most 32,768 generated tokens and 40,960 including context. Seeds are 41000 for smoke, 42000 for the reader, 43000 for controller trajectories and 44000 for ordinary development generation. Reader branch seeds include question, sample, variant, cut and draw. Fresh sensitivity draws use engine seed 46000 and a hash of the training key and cut.
- Every supervised run starts from base with 33,030,144 trainable LoRA parameters, rank 16, alpha 32, dropout 0.05, AdamW, initial configured rate 0.0001, six warmup steps, cosine decay, batch 16, two epochs, seed 0, maximum length 40k. The full control completed 128 steps without a restart, ending at logged loss 0.1958. The comparison uses final adapters. The test suite checked chunked loss, gradients, constant lengths, boundaries and missing or multiple close tags.

## Timing and grading

| RTX stage on 14 Dec | Start–end CET | Wall time | Sampled peak MiB |
|---|---|---:|---:|
| Smoke, 2 × 2 | 18:08:29–18:11:59 | 3m 30s | 87,615 |
| Reader natural paths | 18:11:59–18:47:38 | 35m 39s | 88,947 |
| Reader branches and grading | 18:47:38–20:02:04 | 1h 14m 26s | 89,965 |
| Shared dev base | 20:02:04–21:16:30 | 1h 14m 26s | 89,203 |
| Trace training | 21:16:30–22:28:23 | 1h 11m 53s | 41,317 |
| Trace development and validation | 22:28:23–23:48:03 | 1h 19m 40s | 89,295 |

The six stages occupied 5h 39m 34s on the RTX, including grading. These are elapsed stage times. Billing and exact kernel execution time were unavailable. The 15-second GPU sampler can miss peaks. Reader generation took a median 136.8 seconds and p95 237.9 seconds per wave across 30 waves. Individual request latency was unavailable for the finished runs. Paid-token percentiles measure length only.

The sandbox ran with two workers. On the first pass, 3/80 natural reader programs, 47/1,306 reader branches, 1/158 dev base, 1/159 trace and 2/738 archived label programs timed out or lacked a verdict. None passed the solo retry. These remain failed answers. The label preflight passed all 24 test programs with one worker and again with two. The label audit finished at 13:37:34 CET on 15 December. The judge implementation is pinned in the hash list.

## Remote queue and result locations

Experiment 04 started at 13:31:30 CET on 15 December. At 13:40:18 CET the independent queue began waiting for its verified development output. The RTX sessions survive laptop shutdown and SSH loss. They depend on the instance continuing to run. The queue checks file hashes, ordered keys, row counts, optimizer steps and complete development coverage. A failed implementation check halts subsequent training. Missing results stay unresolved. The separate report process never takes the GPU lock.

| RTX session | Role | Paths under `runs/stop_v3` |
|---|---|---|
| `stop_v3_04` | Full E2B training and development | `logs/04.log`, `logs/e2b.log`, `e2/e2b.ok` |
| `stop_v3_05_06` | E2C, E2D, matched A/B, then separate fresh A/C | `logs/05_06.log`, `logs/supervised-status`, `e2/queue.ok` |
| `stop_v3_relay` | Bring Perun outputs back to the RTX | `relay/return.received`, `e1/dev.ok` |
| `stop_v3_reports` | Generate tables as results arrive | `logs/reports.log`, `dev/<arm>.md`, `dev/<arm>.csv` |

The per-arm validator writes `dev/<arm>.json` and `dev/<arm>.cost.json`. Checkpoints live at `checkpoints/stop_v3/<arm>`. The original versus equal-weight analysis goes to `e2/original-pair.csv`. The matched four-arm files are `e2/factorial.csv`, `e2/factorial-contrasts.csv` and `e2/factorial-hazards.csv`. The updated-reader comparison stays in `e2/fresh/`. Label inputs, verdicts, decisions, lengths and coefficients are recorded under `e2/` in `labels.json`, `strict.jsonl`, `decisions.jsonl` and `labels.sha256`. Time-stamped logs and checksums are authoritative for progress after this snapshot.

## Reproduce the aggregate tables

From the repository root with verified run files and NumPy available, run the following commands. The first two rebuild the snapshot tables. The last command requires all four matched dev outputs on the RTX.

```bash
out=experiments/long_reasoning/results/stop_v3
python3 -m experiments.long_reasoning.pilot_results "$out"
python3 -m experiments.long_reasoning.results "$out" development e2a
python3 -m experiments.long_reasoning.results runs/stop_v3/e2 factorial e2a_matched e2b_matched e2c e2d
```

The development reporter verifies every question, sample, prompt, domain, token count and first closing offset before comparison. The RTX and laptop reproduced the same development CSV by SHA-256. A dry run of the four-arm analysis with identical data in all arms produced 36 group-by-arm rows and zero for all 405 contrasts and their interval endpoints.
