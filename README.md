# QSA4 · Smaller Qwen4 index keys in vLLM

[vLLM PR #77004](https://github.com/vllm-project/vllm/pull/77004) · [Dual NVFP4 results](results/dual-nvfp4/) · [SM120 tests](results/sm120/) · [Patch](qsa4-index-cache.patch) · [Per-item scores](results/) · [Verify results](#verify-the-measurements) · [Try the patch](#try-the-patch)

Qwen4 sparse attention (QSA) builds a search index as it reads your prompt. QSA4 reduces each pooled index key from **128 to 72 bytes (43.75% less storage)**. You choose the main attention KV format independently. Checkpoint weights and unpooled keys keep their original precision.

## RTX 5080 validation on the submitted commit

**With vLLM's NVFP4 main KV already enabled, QSA4 adds 5,538 aggregate token slots (+2.05%) at the same 1,792 MiB cache budget.** On the tested [RadixArk Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4/tree/b5e5f103d0413640b83981af5b9cb932fd0e6d53) checkpoint, that is three additional physical pages. The per-request limit stays at 131,072 tokens.

Each arrow changes only Index K from FP8 to NVFP4. Both runs used [PR commit ff662c7](https://github.com/vllm-project/vllm/commit/ff662c75352d21360e5b74a9ef83d0594ae570fe).

| Main KV held fixed | Combined cache at 69 pages (MiB) | Saved by QSA4 | Reported slots at 1,792 MiB | Additional slots |
|---|---:|---:|---:|---:|
| FP8 | 1,467.60 → 1,448.14 | 19.46 MiB (1.33%) | 161,912 → 163,840 | +1,928 |
| **NVFP4** | **844.98 → 825.52** | **19.46 MiB (2.30%)** | **269,528 → 275,066** | **+5,538** |

At 69 pages, the pooled keys alone shrink from 44.47 to 25.02 MiB. The table uses measured strides at equal page count and separately reports the engine's actual capacity at a fixed budget. The existing vLLM main KV quantizer accounts for the difference between rows. The runtime can spend the freed memory on more pages. Whole-board memory use and saturated concurrency are separate measurements.

### NVFP4 main KV validation

All **18 additional HTTP requests** completed with 256 output tokens and zero preemptions. At 128K, median E2E fell from 169.08 to 164.25 s while decode throughput fell from 13.73 to 13.03 tok/s. Three trials per cell in fixed order are insufficient to claim speedup. The same-build quality run covered 598 items per format. All paired 95% intervals included zero, which leaves quality equivalence unresolved.

[Memory and capacity](results/dual-nvfp4/cache.csv) · [Latency and quality report](results/dual-nvfp4/) · [Request records](results/dual-nvfp4/requests.csv) · [Paired scores](results/dual-nvfp4/items.csv) · [Kernel trace counts](results/dual-nvfp4/trace.csv)

### FP8 main KV validation

**[ff662c7](https://github.com/vllm-project/vllm/commit/ff662c75352d21360e5b74a9ef83d0594ae570fe) passed both SM120 tests and all 18 HTTP requests.** All six requests at the 128K limit completed with 256 generated tokens and no preemptions. The clean PR checkout used precompiled core and MoE extensions matching the parent wheel.

| Input + output | FP8 E2E | NVFP4 E2E | Change in median time |
|---|---:|---:|---:|
| 2,048 + 256 | 21.085 s | 19.409 s | −7.95% |
| 32,768 + 256 | 54.130 s | 50.925 s | −5.92% |
| 130,816 + 256 | 151.145 s | 152.022 s | +0.58% |

These are medians of three requests per cell, FP8 first. The 2K outputs varied within both arms. At each longer length, all six outputs matched. This smoke test establishes that the path runs at 128K. It cannot establish speedup or quality equivalence.

With **1,792 MiB** reserved for the cache, the RadixArk run allocated 84 FP8 pages or 85 NVFP4 pages. Reported aggregate capacity increased from **161,912 to 163,840 tokens**. The context limit stayed at 131,072. A separate trace confirmed packed 72-byte keys during prefill and decode.

[Validation report and commands](results/sm120/) · [18 requests](results/sm120/requests.csv) · [Cache](results/sm120/cache.csv) · [Test results](results/sm120/tests.xml) · [Trace](results/sm120/trace.csv)

> **Scope** · The vLLM patch targets SM12x. The following accuracy, latency curves and equal-capacity results come from earlier prototypes. The NVIDIA checkpoint was tested separately on A800 using SM80 emulation outside this PR.

## How the index is compressed

![Quantization pipeline. Pool four tokens into a 128-dimensional key, split into eight groups of 16, test five scales per group and pack the selected values and scales.](figures/quantization.svg)

For each group, start with `max(abs(x)) / 6`. Multiply by 1.0, 0.8, 0.9, 1.1 and 1.5, clamp to the supported scale range and round each scale to FP8 E4M3. Round the normalized values to their nearest FP4 E2M1 codes. Keep the candidate with the lowest sum of squared reconstruction errors. Only the winning codes and scale are stored.

The row contains **64 bytes of FP4 values + 8 bytes of FP8 scales**. Triton unpacks the key during prefill and decode scoring. Queries remain FP8. A small score change can alter the block selection and the generated text.

### How this relates to qwengine

| Design choice | [qwengine #38](https://github.com/satellitedown/qwengine/pull/38) | [QSA4 for vLLM](qsa4-index-cache.patch#L293-L319) |
|---|---|---|
| Scale selection | [One scale from the absolute maximum](https://github.com/satellitedown/qwengine/blob/7c48d8288c602de343580355b00bf683909fcffc/src/kernels/qsa/indexer.cu#L128-L150) | Five candidates per group, minimum squared error |
| Representation | E2M1, one E4M3 scale per 16 values | Same format and group size |
| Implementation | CUDA in qwengine | Triton in vLLM QSA preparation and scoring |

Both approaches use nearest rounding and the same 72-byte payload. Trying five scales adds encoding work. The results below compare index formats within vLLM. We have no matched cross-engine speed or accuracy comparison with qwengine.

See also vLLM's [MiniMax M3.1 implementation](https://github.com/vllm-project/vllm/pull/64111) and [Qwen4 main KV support](https://github.com/vllm-project/vllm/pull/72087).

## Earlier benchmark configurations

| GPU | Checkpoint and revision | Main KV | Index K | Context limit and reasoning |
|---|---|---|---|---|
| RTX 5080 | [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4/tree/b5e5f103d0413640b83981af5b9cb932fd0e6d53) `b5e5f103` | FP8 | FP8 → NVFP4 | 128K, reasoning off |
| A800 | [nvidia/Qwen4-35B-A3B-NVFP4](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4/tree/00b1f612ea8c24739c2fc38d010d92ce54349e22) `00b1f612` | BF16 | BF16 → NVFP4 | 384K, xhigh |

Each study held weights and main KV precision fixed. Compare the two index formats **within each GPU**. [Provenance and sampling settings](results/README.md#how-the-runs-differ) include full revision IDs, generation limits and judge settings.

## Memory at equal capacity

![Each panel uses its own baseline. RTX 5080 saves 19.46 MiB over FP8. A800 emulation saves 488.75 MiB over BF16.](figures/memory.svg)

| Pooled key storage | Reference | NVFP4 | Saved | Reduction |
|---|---:|---:|---:|---:|
| RTX 5080 · 69 pages | 44.47 MiB | 25.02 MiB | **19.46 MiB** | 43.75% |
| A800 · 1,024 blocks | 680.00 MiB | 191.25 MiB | **488.75 MiB** | 71.88% |

The earlier 5080 prototype with **FP8 main KV** reduced the measured minimum cache budget from **1,468 to 1,449 MiB**. With a fixed allocation, the engine can use the space for more cache capacity. The A800 calculation uses 1,024 blocks × 272 rows × 10 layers × 256 or 72 bytes. Its baseline stores twice as many bytes per key as FP8 and its pool is larger.

[Page accounting](results/prefix_capacity.csv) · [Equal-capacity trials](results/memory_equal_capacity.csv)

## Accuracy and language modeling

| Benchmark | RTX 5080 · FP8 | RTX 5080 · NVFP4 | A800 · BF16 | A800 · NVFP4 emulation |
|---|---:|---:|---:|---:|
| GPQA Diamond | 137/198 | 139/198 | 169/198 | 171/198 |
| IFBench strict | 67/300 | 68/300 | 134/300 | 134/300 |
| IFBench loose | 87/300 | 87/300 | 158/300 | 162/300 |
| AA-LCR · local judge | 61/98 | 61/98 | 82/93 | 82/93 |

Each device ran 598 pairs. Both IFBench metrics use the same 300 pairs. Seven A800 and two RTX 5080 AA-LCR pairs lacked a decision on at least one side. On the 5080, GPQA used the same patched runtime for both arms. IFBench and AA-LCR compared stock FP8 with a patched build.

**Equal scores can hide changes.** On A800, both formats passed 134 strict IFBench items. The NVFP4 run gained 16 items and lost 16 others. The observed scores do not establish accuracy equivalence.

| RTX 5080 holdout · 102 documents, 755,354 target tokens | FP8 | NVFP4 |
|---|---:|---:|
| Mean negative log likelihood | 0.746483 | 0.746287 |
| Perplexity | 2.109569 | 2.109153 |

PPL changed by −0.0197% (95% interval −0.0973% to +0.0471%). Final top-1 tokens matched on 100/102 documents. Mean KL was 0.0284.

[A800 scores](results/a800_items.csv) · [RTX 5080 scores](results/rtx5080_items.csv) · [Holdout losses](results/rtx5080_holdout.csv) · [Gains, losses and exclusions](results/README.md)

## Latency and trade-offs

### RTX 5080 · same runtime, free generation

![Decode time change versus FP8 by prompt length, split by output length. A positive value means slower. The largest regression was 2.68% at 2,048 inputs and 1,024 outputs.](figures/decode.svg)

The 2,048 + 1,024 case exceeded the 2% regression threshold in the [archived analysis](results/noninferiority.csv). The 2,048 + 256 and 16,384 + 256 cases were inconclusive against that threshold. Each point is a measured workload. Lines connect observations only within an output length.

| Input + output tokens | FP8 ms/token | NVFP4 ms/token | Paired change | NVFP4 faster |
|---|---:|---:|---:|---:|
| 2,048 + 256 | 18.615 | 18.915 | +1.61% | 1/20 |
| 8,192 + 256 | 18.352 | 18.374 | +0.01% | 9/20 |
| 16,384 + 256 | 19.091 | 19.476 | +1.98% | 0/20 |
| 32,768 + 256 | 19.276 | 19.255 | -0.13% | 6/10 |
| 65,536 + 256 | 19.479 | 19.325 | -0.79% | 10/10 |
| 130,816 + 256 | 20.669 | 20.608 | -0.22% | 9/10 |
| 2,048 + 1,024 | 18.763 | 19.246 | +2.68% | 0/20 |
| 8,192 + 1,024 | 18.967 | 18.959 | -0.06% | 14/20 |
| 130,048 + 1,024 | 20.615 | 20.578 | -0.16% | 9/10 |

[Free generation](results/performance_free.csv) · [Fixed token runs](results/performance_fixed.csv) · [Protocol comparison](results/contrast.csv)

### End-to-end request and batch time

| GPU and reference | Workload | Reference | NVFP4 | Paired change | NVFP4 faster |
|---|---|---:|---:|---:|---:|
| RTX 5080 · stock FP8 | AA-LCR, 1 request | 158.35 s | 179.61 s | +13.27% | 4/100 |
| A800 · BF16 | AA-LCR, batch of 4 | 56.30 s | 120.75 s | +106.78% | 0/7 |
| A800 · BF16 | GPQA, batch of 4 | 73.37 s | 51.99 s | +0.97% | 3/7 |
| A800 · BF16 | IFBench, batch of 4 | 99.43 s | 102.97 s | −8.98% | 6/8 |

**Reading both latency tables.** Time columns are medians for each arm. The paired change is the median of `100 × (NVFP4 / reference − 1)` across matched runs. Positive values mean slower. The ratio of separate medians can have the opposite sign, as in the A800 GPQA and IFBench rows.

AA-LCR on the 5080 compares different runtime builds. A800 timings cover only the 22 matched batches that passed peer checks at both measurement boundaries, using separate cards. Output lengths varied. These results include the full cost of generation and cannot isolate the quantizer's cost.

[RTX 5080 paired times](results/aalcr_paired_seconds.csv) · [A800 batch observations](results/a800_batches.csv)

## Verify the measurements

From a clone of this repository with Python 3.10+ and the standard library, run

```bash
python -B verify_sm120.py
python -B verify_dual.py
python -B verify_scores.py
python -B summarize.py
python -B render_figures.py
```

The scripts check 36 SM120 HTTP requests across two main KV formats, 598 new paired items, 1,196 earlier item pairs, holdout metrics and 88 timing summaries. They also regenerate the three SVG figures. Raw prompts, answer keys, model outputs and weights are excluded. See the [audit guide](results/README.md) for the limits of independent verification.

In the earlier prototype data, B0 denotes BF16, B1 FP8, A1 single-scale NVFP4 and A2 five-candidate NVFP4. H6 is a separate experimental prefix variant excluded from the patch and the curves.

## Try the patch

To test the patch, use a clean vLLM checkout next to this repository on an SM120 machine. From the vLLM checkout run

```bash
git switch --detach e39b6b5187807e8296595eb4488ef87c2e9bb3e4
git apply --check ../qsa4-index-cache/qsa4-index-cache.patch
git apply ../qsa4-index-cache/qsa4-index-cache.patch
# Build vLLM from this checkout and install its test dependencies.
python -m pytest -q tests/models/quantization/test_qwen4_qsa_nvfp4.py
```

The patch matches [the submitted commit](https://github.com/vllm-project/vllm/pull/77004/commits/ff662c75352d21360e5b74a9ef83d0594ae570fe). The checkpoint-free tests cover preparation and paged scoring with CUDA graph replay. Both tests passed on the RTX 5080 at the linked commit. CPU-only runs skip both tests.

For a matched Qwen4Exp comparison change only the attention setting between runs.

```bash
# Reference
--attention-config '{"indexer_kv_dtype":"fp8"}'
# Candidate
--attention-config '{"indexer_kv_dtype":"nvfp4"}'
```

The candidate requires fused QSA preparation, four index query heads, one index key head, dimension 128 and four-token pooling. Check the actual cache page count, main KV precision and output lengths before interpreting results.

## License

Apache-2.0. The patch modifies [vLLM](https://github.com/vllm-project/vllm) and preserves its attribution.
