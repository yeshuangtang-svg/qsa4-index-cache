# RTX 5080 · NVFP4 main KV with two Index K formats

[Project](../../README.md) · [PR #77004](https://github.com/vllm-project/vllm/pull/77004) · [Tested commit ff662c7](https://github.com/vllm-project/vllm/commit/ff662c75352d21360e5b74a9ef83d0594ae570fe) · [Earlier FP8 main KV run](../sm120/)

**With vLLM's NVFP4 main KV enabled, switching the pooled index from FP8 to NVFP4 saved 19.46 MiB per 69 pages.** At a fixed 1,792 MiB cache budget the engine allocated three additional pages and reported **5,538 more aggregate token slots (+2.05%)**. The single-request limit stayed at 131,072 tokens. We did not measure saturated concurrency.

## Where the memory goes

[Cache data](cache.csv) cover both runs on the same PR commit. Compare adjacent rows with the same main KV dtype. The first two rows are the [previous FP8 main KV measurements](../sm120/cache.csv). The final two are the new experiment.

| Main KV | Index K | Main KV at 69 pages | Pooled keys at 69 pages | Combined at 69 pages | Pages at 1,792 MiB | Reported token slots |
|---|---|---:|---:|---:|---:|---:|
| FP8 | FP8 | 1,423.13 MiB | 44.47 MiB | 1,467.60 MiB | 84 | 161,912 |
| FP8 | NVFP4 | 1,423.13 MiB | 25.02 MiB | 1,448.14 MiB | 85 | 163,840 |
| NVFP4 | FP8 | 800.51 MiB | 44.47 MiB | 844.98 MiB | 146 | 269,528 |
| **NVFP4** | **NVFP4** | **800.51 MiB** | **25.02 MiB** | **825.52 MiB** | **149** | **275,066** |

The 69-page columns use the measured tensor strides to hold page count constant. Per page across 10 QSA layers, the main allocation is `10 × 2,112 × (1,024 or 576)` bytes and the index adds `10 × 528 × (128 or 72)` bytes. A compressed key uses 64 bytes for values and 8 for scales. The index therefore saves `69 × 10 × 528 × 56 = 20,401,920` bytes. Values round independently.

The **43.75%** reduction applies to pooled keys. Compressing those keys reduces the combined pool by **1.33%** with FP8 main KV and **2.30%** with NVFP4 main KV. The main KV reduction comes from vLLM's existing `--kv-cache-dtype nvfp4` support. The 69-page figures are estimates from layout, separate from the actual allocations in the final two columns. No minimum-budget sweep was run. Fixed-budget serving spends freed space on additional pages, so these savings need not appear in whole-board GPU readings.

## HTTP regression with NVFP4 main KV

[18 request records](requests.csv) · [Medians](medians.csv) · [Sampled launches](trace.csv)

| Input + output | E2E, FP8 index | E2E, NVFP4 index | Change | TTFT in seconds, FP8 → NVFP4 | Decode tok/s, FP8 → NVFP4 |
|---|---:|---:|---:|---:|---:|
| 2,048 + 256 | 20.939 s | 20.639 s | −1.43% | 2.320 → 2.225 | 13.71 → 13.84 |
| 32,768 + 256 | 58.485 s | 55.770 s | −4.64% | 39.905 → 36.557 | 13.39 → 13.49 |
| 130,816 + 256 | 169.081 s | 164.251 s | −2.86% | 150.521 → 145.599 | 13.73 → 13.03 |

Each launch used one warm-up and three measured requests per length. FP8 Index K ran first. All 18 measured requests returned 256 tokens without preemption. Fixed input prefixes matched across the four configurations. At each longer length all six outputs in this run matched. At 2K all six differed, including repeats within a format. Output group numbers describe equality only within one length and this run.

Each metric is a separate median. E2E change is `100 × (median NVFP4 / median FP8 − 1)`. At 128K median decode throughput fell **5.11%** even though TTFT fell. The three trials per cell in fixed order cannot establish a speedup or a repeatable regression. TTFT includes HTTP overhead, decode spans 255 token intervals and E2E includes stream closure. Board memory is the highest sample per trial at roughly 200 ms intervals. Sampling, WSL clock drift and other allocations limit its interpretation.

A separate 32K trace with both caches in NVFP4 showed main KV with shape `[149, 2112, 2, 288]` and pooled keys with shape `[149, 528, 1, 72]`. Index queries stayed FP8. The sampled prefill and decode steps each had 10 NVFP4 attention launches, 10 paged scoring launches and 42 graph launches. Service shutdown emitted cleanup and semaphore warnings after measurement.

## Quality on the same build

[Per-item paired flags](items.csv) · [Scores and paired intervals](quality.csv)

| Evaluation | FP8 Index K | NVFP4 Index K | Difference (pp) | Paired 95% interval (pp) | Wins / losses |
|---|---:|---:|---:|---:|---:|
| GPQA Diamond | 136/198 | 133/198 | −1.52 | [−7.58, +4.55] | 16 / 19 |
| IFBench strict | 70/300 | 73/300 | +1.00 | [−2.67, +4.67] | 16 / 13 |
| IFBench loose | 86/300 | 89/300 | +1.00 | [−2.67, +4.67] | 17 / 14 |
| AA-LCR, local judge | 60/95 | 59/95 | −1.05 | [−10.53, +8.42] | 10 / 11 |

Each format produced 598 responses with reasoning disabled, greedy generation and a 2,048-token cap. GPQA and IFBench used batches of up to eight, AA-LCR used single requests. IFBench scores the same responses twice. AA-LCR used a local FP8 judge blinded to format and reused judgments for identical question-response pairs. Four FP8 and one NVFP4 judgments were unparseable. The table uses the 95 pairs with two valid judgments. Empty score fields denote missing judgments.

GPQA hit the output limit on 9 FP8 and 17 NVFP4 responses. Among the 176 pairs where both stopped before the cap, the scores were 128 and 131. This subset is selected after generation and cannot isolate the effect of quantization. The intervals all span zero and do not demonstrate equivalence.

The paired bootstrap sampled per-item correctness differences with replacement using NumPy `default_rng(320361)`, 20,000 draws of the matched sample size per metric and the 2.5th and 97.5th percentiles of mean differences in percentage points. Wins and losses are for NVFP4 relative to FP8. Earlier FP8 main KV quality scores used other builds and are excluded here.

## Reproduce and audit

On one RTX 5080, use the [same build, checkpoint and serving command](../sm120/README.md#reproduction-settings) with RadixArk Qwen4-35B-A3B-NVFP4, TP=1, FP8 PLE on SSD and 16 GiB CPU expert offload. Set `--kv-cache-dtype nvfp4` for both launches. Change only the index option between them.

```bash
# Reference
--attention-config '{"indexer_kv_dtype":"fp8"}'
# Candidate
--attention-config '{"indexer_kv_dtype":"nvfp4"}'
```

Keep the cache budget at 1,879,048,192 bytes, context at 131,072, scheduler budget at 512 and long-prefill threshold at 128. Use PIECEWISE graphs, compilation mode NONE, prefix caching off and asynchronous scheduling off. The timing and task evaluations are separate runs.

Run `python -B verify_dual.py` from the repository root. It checks layout arithmetic and recorded capacity changes, recomputes timing medians and paired scores, and checks trace counts and missing labels. The CSV files use local pair numbers within each task. They omit prompts, answers, hashes, source identifiers, timestamps and machine paths. The checker cannot rerun generation or independently validate judgments from these summaries.
