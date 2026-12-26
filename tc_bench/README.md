# tc_bench: our 27B model on ThinkingCap's benchmarks

BottleCap AI compressed Qwen3.8-27B's thinking into
[ThinkingCap-Qwen3.8-27B](https://bottlecapai.com/post/thinkingcap-qwen3-8-27b/) (post of 2026-09-22): −37.2% mean
thinking at −0.86 pp average accuracy over 12 benchmarks at reasoning effort `xhigh`. This folder runs **the same
12 benchmarks, with the same settings, on three models through one harness**: the base model, our adapter
(`checkpoints/27b/grpo`, merged into full weights) and ThinkingCap itself. Running ThinkingCap through our harness
is what makes the comparison fair: BottleCap's harness is internal, so their numbers and ours can differ by harness
alone. Their published numbers are printed next to ours as a check of the harness (`report.py`).

## What is the same as BottleCap, and what is not

| | BottleCap | here |
|---|---|---|
| Engine | vLLM 0.29.0, one H200, bf16 weights and KV cache | same (`.venv_tc`), one H200 per job on Perun |
| Window / caps | 262,144; 253,952 per response; AA-LCR 131,072; τ² 65,536 per turn | same |
| Decoding | MTP speculative k=3; T 1.0, top_p 0.95, top_k 20, min_p 0 | same; presence/repetition penalty 0/1 (model card) |
| Effort | `xhigh` (the template's default) | same, sent explicitly |
| Seeds | AIME26 32; HMMT×2, GPQA, IFBench 16; LCB, RWQA, AA-LCR, τ² 8; TB 4; MMLU-Pro, MMMLU 1 | same |
| Question sets | AIME26 30, HMMT Feb26 33, Nov25 30, GPQA-D 198, LCB v6 175, MMLU-Pro 12,032, MMMLU 10k sample (9,996 graded), IFBench 300, RWQA 765, AA-LCR 100, τ² 278, TB2.1 89 | same counts; LCB v6 = the 175 problems new in release v6 (`test6.jsonl`); datasets pinned to their last revision on or before 2026-09-22 |
| Metrics | accuracy ± t-interval (Wilson for 1 seed); Δ mean / matched Δ thinking; truncated %, looping % | same definitions (`report.py`); loop detector: last 20k chars compress below 10% with zlib (theirs is unpublished) |
| Prompts | not published | each benchmark's own harness: MathArena, lcb_runner, IFBench, AA-LCR README, RWQA's built-in instruction; simple-evals template for GPQA / MMLU-Pro / MMMLU |
| Graders | not published | MathArena parser, lcb_runner testing_util (sandboxed), IFBench prompt-level loose (its headline), final-answer MCQ extractor + simple-evals multilingual patterns |
| MMMLU sample | 10,000, fixed seed (not published) | 10,000 with seed 0: **a different sample** |
| AA-LCR judge | not published | v1.1 prompts; `JUDGE=api` = the dataset's official checker (GPT-5.6 Luna, needs an OpenAI key, a few dollars), default `JUDGE=local` = the base model at effort `low` |
| τ² user simulator | not published | τ²-bench v1.0.1; default: the base model without thinking at T 0 on a second card; `TAU2_USER=api` = τ²'s default gpt-4.1 (API cost, roughly $200–500 for 3 models) |
| Terminal-Bench | Terminus-2 under Harbor, 3 h per trial | same, Harbor 0.6.1, dataset `terminal-bench/terminal-bench-2-1`; needs Docker (see below) |

Where the harness has to choose, it chooses the same for all three models. So **the deltas against base are the
result**, and absolute numbers are comparable to BottleCap's only where the harness check agrees.

One thing to expect: our adapter was trained on rollouts capped at 4–6k tokens (RL domain means 0.1–2.6k).
Here base thinking runs 1k–73k tokens per response. On AIME/HMMT/LCB/Terminal-Bench the model is far outside
what it was trained on. That is the interesting part of this test, but results there can differ a lot from the
60% / +0.0 pp on our own four benchmarks.

## Running it on Perun

```bash
# once, on the login node (no GPU used): environments, benchmarks, ThinkingCap weights (~55 GB)
# first accept the terms of huggingface.co/datasets/Idavidrein/gpqa and huggingface.co/bottlecapai/ThinkingCap-Qwen3.8-27B
cd "$PERUN_BASE/repo"
export HF_HOME=$PWD/../hf_cache UV_CACHE_DIR=$PWD/../uv_cache TMPDIR=$PWD/../tmp PATH=$PWD/../bin:$PATH
HF_TOKEN=hf_... bash tc_bench/chains/setup.sh                   # ends with SETUP OK

bash tc_bench/chains/submit.sh smoke base          # ~30 min on one card: 2 questions x 1 seed of everything
bash tc_bench/chains/submit.sh all                 # merge + 15 one-card jobs + 3 two-card τ² jobs + judge + grading
cat tc_bench/runs/report.md                        # the tables, when the grading job has finished
```

Every unit is resumable: a job that hits its limit is submitted again with
`bash tc_bench/chains/submit.sh unit <model> <group>` and continues where it stopped. The smoke log shows
the tokens/s and KV-cache use (`MAX_NUM_SEQS`, default 128, is the knob). Use that measured rate to correct
the estimate below before running `all`.

## Terminal-Bench 2.1

Harbor runs each task in a Docker container. Perun has Apptainer/Singularity but no Docker. Two options:

* **The RTX PRO 6000 box (recommended, faithful):** copy `checkpoints/27b/grpo` (the 300 MB adapter) there,
  `TBENCH_HOST=1 bash tc_bench/chains/setup.sh` (vLLM, Harbor, both released models, the merge), then
  `bash tc_bench/chains/job.sh <model> tbench` for base, ours and thinkingcap. Copy `tc_bench/runs/*/tbench2.1`
  back to Perun before the report.
* **Perun with Singularity (experimental):** Harbor 0.6.1 has `--env singularity`; install Harbor into
  `.venv_harbor` and `TB_ENV=singularity bash tc_bench/chains/submit.sh unit <model> tbench`. Containers then
  run differently than in BottleCap's setup (no root, other networking); check the error rate before trusting it.

## Cost

Token budget from BottleCap's measured means (per response × questions × seeds). Ours is assumed to compress like
ThinkingCap. If it compresses less on the long benchmarks, it costs up to the base amount.

| | base | ThinkingCap | ours (assumed) |
|---|---:|---:|---:|
| 10 static benchmarks | 225 M tokens | 131 M | ~131 M |
| τ² (agent only) | 14 M | 11 M | ~11 M |
| Terminal-Bench | 32 M | 30 M | ~30 M |

27B on one H200 with MTP and long sequences: about 4,000 tokens/s (3,000–6,000). The 27B probe measured 2,505 on a
short job without MTP. The smoke test measures the real rate.

| Perun (H200 GPU-hours) | 3 models | base + ours only |
|---|---:|---:|
| static generation | 34 (23–45) | 25 (17–33) |
| server starts, long-response tails, AA-LCR prefill | ~7 | ~5 |
| τ² (two cards: agent + local user simulator) | ~15 | ~10 |
| AA-LCR judge (local) | ~1 | ~1 |
| **total** | **~57 (40–85)** | **~41 (30–60)** |

Wall time: the 15 + 3 jobs run in parallel, so roughly one day if the queue lets them start.

**RTX PRO 6000 alone** (96 GB, 1.8 TB/s against the H200's 4.8): the model fits (51 GB weights; the KV cache is small
because only 16 of 64 layers have full attention, 64 KiB per token), but decoding is ~3× slower: about 1,300 tokens/s.
That gives ~104 h for the static benchmarks of three models, ~15 h of τ² (the local user simulator does not fit
beside the agent, so it would have to use the API), and 30–45 h of Terminal-Bench. **About 150–170 h, a week of
continuous running.** It is enough for Terminal-Bench, which needs Docker and is limited by container time, not
by GPU speed.

## Files

`common.py` settings · `build_data.py` question files · `merge_adapter.py` LoRA → full checkpoint (vision and MTP
kept) · `generate.py` resumable client for `vllm serve` · `grade.py` + `lcb_worker.py` scorers ·
`collect_agentic.py` τ² / Harbor outputs → the same format · `report.py` the tables ·
`chains/` setup, serve, job, submit · `vendored/` MathArena, lcb_runner, IFBench graders and the MCQ extractor.
