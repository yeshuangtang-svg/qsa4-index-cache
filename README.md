# QSA4 · NVFP4 index keys for Qwen4 in vLLM

[Draft vLLM PR #77004](https://github.com/vllm-project/vllm/pull/77004) · [Patch](qsa4-index-cache.patch) · [Measurements](results/) · [Audit benchmark scores](results/README.md) · [Recompute timings](summarize.py)

**Can an already quantized Qwen4 model use less memory for long prompts?** Yes, within a specific cache. Both studies used NVFP4 model weights from different publishers. During inference, Qwen4 sparse attention (QSA) also creates an index of the input. We compress the pooled keys in that index to **72 bytes per key**, saving **43.75% over FP8**. At 128K on our RTX 5080 with RadixArk weights this saved **19.46 MiB**, or about **1.3% of the shared cache budget**.

## What changes

```text
Token representations
  ├─ Main K and V ────────────────────────────────► attention on selected blocks
  │                                                           ▲
  └─ Index keys → pool four tokens → store 72 B → score → select blocks
                                                  ▲
                                         FP8 index queries
```

One pooled key has 128 elements. Each group of 16 gets an E4M3 scale selected from five candidates by squared reconstruction error. The row stores 64 bytes of E2M1 values and eight scale bytes. Prefill and decode scoring unpack the keys inside the Triton kernels. The raw key ring, main attention cache and checkpoint keep their own precision. The feature is opt-in. A small scoring error can change the selected blocks and generated tokens.

[qwengine #38](https://github.com/satellitedown/qwengine/pull/38) previously implemented NVFP4 QSA block keys in another engine, also with one scale per 16 elements. Related vLLM implementations include [MiniMax M3.1 index quantization](https://github.com/vllm-project/vllm/pull/64111) and [Qwen4 main KV quantization](https://github.com/vllm-project/vllm/pull/72087). This patch targets the **Qwen4 pooled index key** on NVIDIA SM12x.

## Test checkpoints and cache settings

| GPU, checkpoint revision and main KV | Reference index → packed index | Capacity held fixed | Pooled index memory | Saved |
|---|---|---|---:|---:|
| RTX 5080 · [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4/tree/b5e5f103d0413640b83981af5b9cb932fd0e6d53) (`b5e5f103`) · FP8 main KV | FP8 → NVFP4 | 69 pages, 128K context | 44.47 → 25.02 MiB | 19.46 MiB |
| A800 · [nvidia/Qwen4-35B-A3B-NVFP4](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4/tree/00b1f612ea8c24739c2fc38d010d92ce54349e22) (`00b1f612`) · BF16 main KV | BF16 → NVFP4 | 1,024 blocks, 272 rows × 10 layers per block | 680 → 191.25 MiB | 488.75 MiB |

Each GPU used the same checkpoint for both index formats. [Revision records and evaluation settings](results/README.md#how-the-runs-differ) identify the two snapshots. The second row uses a separate **SM80 emulation** experiment with CPU PLE. The submitted patch does not support A800. The first row used an earlier prototype. Running the exact PR head with the NVIDIA checkpoint on SM120 is still pending. Differences in cache capacity and reference precision preclude comparing the two savings directly.

At equal capacity the 5080 minimum cache budget fell from 1,468 to 1,449 MiB. Keeping a fixed allocation can instead leave more capacity in the pool. See [equal-capacity trials](results/memory_equal_capacity.csv) and [page accounting](results/prefix_capacity.csv).

### Quality

**Inspect all 1,196 paired observations** in the [A800 results](results/a800_items.csv) and [RTX 5080 results](results/rtx5080_items.csv). The [audit guide](results/README.md) shows every gain, loss, unresolved count and length-stop count by task. Run `python -B verify_scores.py` to check these data against the summary and [102 document-level holdout records](results/rtx5080_holdout.csv).

| Task | A800 · NVIDIA weights · BF16 → NVFP4 index | RTX 5080 · RadixArk weights · FP8 → NVFP4 index |
|---|---:|---:|
| GPQA Diamond | 169 → 171 / 198 | 137 → 139 / 198 |
| IFBench strict | 134 → 134 / 300 | 67 → 68 / 300 |
| IFBench loose | 158 → 162 / 300 | 87 → 87 / 300 |
| AA-LCR, locally judged paired examples | 82 → 82 / 93 | 61 → 61 / 98 |

[Counts](results/benchmarks.csv) exclude 7 and 2 unresolved AA-LCR pairs respectively. IFBench used xhigh reasoning on A800 and thinking disabled on the 5080. On the 5080, IFBench and AA-LCR compare stock FP8 against a patched runtime. Compare within each column only.

The 5080 [holdout](results/quality.csv) covered 102 documents and 755,354 target tokens. PPL changed from 2.109569 to 2.109153 (−0.0197%, 95% interval −0.0973% to +0.0471%). Final top-1 tokens matched on 100/102 documents and mean KL was 0.0284. Similar aggregate scores do not establish output equivalence.

### Latency costs

Positive percentages indicate longer time. With both formats in the same patched runtime, [free generation](results/performance_free.csv) produced these median paired changes in decode time.

| Prompt + output tokens | Pairs | Change |
|---|---:|---:|
| 2,048 + 1,024 | 20 | +2.68% |
| 16,384 + 256 | 20 | +1.98% |
| 32,768 + 256 | 10 | −0.13% |
| 65,536 + 256 | 10 | −0.79% |
| 130,048 + 1,024 | 10 | −0.16% |

Against **stock FP8**, [100 paired AA-LCR requests](results/aalcr_paired_seconds.csv) took 13.27% longer at the median on the 5080, with 96 slower pairs. Builds and generated lengths differed. The [A800 observations](results/a800_batches.csv) used separate cards and different output lengths. Seven four-request AA-LCR batches were 106.78% slower at the median under emulation. These measurements cannot isolate the kernel cost. We make no general speedup claim.

## Inspect and test

Run `python summarize.py` here with Python 3.10+ and the standard library. It checks all 88 timing summaries from [fixed](results/performance_fixed.csv) and free runs against [archived statistics](results/noninferiority.csv). The change is the median of paired percentages, computed as `100 × (candidate / reference − 1)` for each pair. [Protocol comparison](results/contrast.csv) separates fixed and free generation.

In the tables, B0 denotes BF16, B1 FP8, A1 a basic NVFP4 scale and A2 five-candidate NVFP4. H6 is a separate experimental FP8-prefix variant excluded from the patch. The published data include item-level scores, document-level losses and paired timings. They omit prompts, generated text, model weights and private runtime files.

To test the patch, use a clean vLLM checkout next to this repository on an SM120 machine. From the vLLM checkout run

```bash
git switch --detach e39b6b5187807e8296595eb4488ef87c2e9bb3e4
git apply --check ../qsa4-index-cache/qsa4-index-cache.patch
git apply ../qsa4-index-cache/qsa4-index-cache.patch
# Build vLLM from this checkout and install its test dependencies.
python -m pytest -q tests/models/quantization/test_qwen4_qsa_nvfp4.py
```

The patch matches [the submitted commit](https://github.com/vllm-project/vllm/pull/77004/commits/ff662c75352d21360e5b74a9ef83d0594ae570fe). The checkpoint-free tests cover preparation and paged scoring with CUDA graph replay. Two tests passed on an earlier 5080 overlay. CPU-only runs skip both tests.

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
