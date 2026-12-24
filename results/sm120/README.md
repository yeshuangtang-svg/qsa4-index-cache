# RTX 5080 validation of vLLM #77004

**24 December 2026** · [PR](https://github.com/vllm-project/vllm/pull/77004) · [Tested commit ff662c7](https://github.com/vllm-project/vllm/commit/ff662c75352d21360e5b74a9ef83d0594ae570fe) · [Back to QSA4](../../README.md)

**2/2 original tests passed, 18/18 measured HTTP requests completed, zero preemptions.** All six requests at the context limit consumed 130,816 input tokens and returned 256 tokens. This was a functional regression check. The earlier [accuracy and benchmark studies](../README.md) were not repeated.

## Build and test evidence

| Component | Verified setting |
|---|---|
| Device | GeForce RTX 5080, 16 GB, compute capability 12.0, WSL2 |
| GPU software | Driver 616.92, CUDA runtime 13.0, nvcc 13.2 |
| Frameworks | PyTorch 2.14.0+cu130, Triton 3.8.0, FlashInfer 0.7.7 |
| Python and Triton checkout | `ff662c75352d21360e5b74a9ef83d0594ae570fe`, clean worktree |
| Precompiled core and MoE extensions | Byte-identical to the wheel for parent `e39b6b5187807e8296595eb4488ef87c2e9bb3e4` |
| Model | [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4), FP8 main KV |

The editable installation used vLLM's precompiled-extension option. The PR changes Python, Triton, tests and documentation. No CUDA C++ extensions were rebuilt for this run. The NVIDIA checkpoint has only been tested in the separate A800 study.

Run the upstream test file from the prepared PR checkout on SM120.

```bash
git rev-parse HEAD
git status --porcelain
python -m pytest -v -s tests/models/quantization/test_qwen4_qsa_nvfp4.py --junitxml=sm120-tests.xml
```

The [sanitized JUnit results](tests.xml) show 10.135 s for the suite, with no failures, errors or skips. `test_prepare` compares the packed bytes against a five-candidate reference. `test_paged_scores` captures the scoring kernels and replays them three times per case with changed page tables.

## HTTP serving

Two independent launches used the same settings except for `indexer_kv_dtype`. FP8 ran first. Each length had one warm-up and three measured requests per format. The client sent a single request at a time with explicit token IDs. Inputs were identical across both arms at each length. The client used greedy streaming with `temperature=0`, `ignore_eos=true` and `max_tokens=256`.

| Input + output | FP8 E2E | NVFP4 E2E | Change in median time |
|---|---:|---:|---:|
| 2,048 + 256 | 21.085 s | 19.409 s | −7.95% |
| 32,768 + 256 | 54.130 s | 50.925 s | −5.92% |
| 130,816 + 256 | 151.145 s | 152.022 s | +0.58% |

Change is `100 × (median NVFP4 / median FP8 − 1)`. Negative means lower latency. These are separate runs in a fixed order. The sample is too small to infer a speedup. Compare with the [earlier paired performance study](../../README.md#latency-and-trade-offs) only after accounting for the different configurations and timing methods.

| Input | Index K | TTFT (s) | Input tok/s | Decode tok/s | TPOT (ms) | Peak board MiB |
|---:|---|---:|---:|---:|---:|---:|
| 2,048 | FP8 | 2.229 | 918.7 | 13.53 | 73.92 | 9,698 |
| 2,048 | NVFP4 | 2.000 | 1,024.1 | 14.65 | 68.28 | 9,616 |
| 32,768 | FP8 | 35.039 | 935.2 | 14.07 | 71.08 | 9,699 |
| 32,768 | NVFP4 | 32.995 | 993.1 | 14.22 | 70.31 | 9,617 |
| 130,816 | FP8 | 132.758 | 985.4 | 13.08 | 76.45 | 9,701 |
| 130,816 | NVFP4 | 132.513 | 987.2 | 13.07 | 76.51 | 9,620 |

[Request records](requests.csv) · [Medians](medians.csv)

TTFT includes HTTP overhead. Input throughput is prompt length divided by TTFT. Decode covers 255 intervals from the first to last generated token. E2E uses a monotonic clock through stream closure. Peak board memory is the maximum sampled across the three requests at roughly 200 ms intervals. WSL wall-clock drift and background allocations limit interpretation of these samples.

**Output variation.** The six 2K responses were all distinct, including within each arm. At 32K the six responses matched exactly, and at 128K the six responses also matched. This does not establish model-wide accuracy or explain the 2K variation. The `output_group` integer represents equality within one input length only. The export excludes prompts, responses, digests, host identifiers, timestamps and local paths.

## Cache layout and kernel dispatch

Both arms used a **1,792 MiB cache budget**. The engine allocated one more page with NVFP4 and reported 1,928 more aggregate token slots. The per-request context limit stayed at 131,072.

| Index K | Bytes/key | Pages | Pooled key memory | Aggregate capacity |
|---|---:|---:|---:|---:|
| FP8 | 128 | 84 | 54.14 MiB | 161,912 tokens |
| NVFP4 | 72 | 85 | 30.82 MiB | 163,840 tokens |

[Cache measurements](cache.csv) use 10 layers × pages × 528 keys per page × bytes per key. The packed row has 64 bytes of E2M1 values and 8 E4M3 scales, a **43.75% reduction per key**. Normalizing both shapes to 69 pages gives 44.47 vs 25.02 MiB (19.46 MiB saved before rounding). The final run did not rescan the minimum cache budget.

An [independent 32K trace](trace.csv) sampled one prefill step and one decode step on the NVFP4 arm. Each showed 42 graph launches, 10 prepare launches, 10 paged scoring launches, 10 persistent top-k launches and 10 sparse attention launches. QSA ran at piecewise graph boundaries. The scorer received a uint8 view of shape `[85, 528, 1, 72]` with FP8 queries and BF16 raw key state. The prefill and decode kernels inline unpacking. No fallback to FP8 index storage was observed.

## Reproduction settings

Set `MODEL` to the local, trusted RadixArk checkpoint. Launch one arm at a time. Repeat with `INDEX_K=nvfp4`. Use an isolated environment with the matching dependencies.

```bash
export VLLM_USE_BREAKABLE_CUDAGRAPH=1
INDEX_K=fp8
python -m vllm.entrypoints.cli.main serve "$MODEL" \
  --host 127.0.0.1 --served-model-name qsa4 --skip-tokenizer-init \
  --trust-remote-code --language-model-only --tensor-parallel-size 1 \
  --dtype bfloat16 --kv-cache-dtype fp8 --gpu-memory-utilization 0.90 \
  --attention-config "{\"indexer_kv_dtype\":\"$INDEX_K\"}" \
  --cpu-offload-gb 16 --cpu-offload-params experts \
  --engram-config '{"disk_offload":true,"dp_shared_memory":false}' \
  --max-model-len 131072 --max-num-seqs 16 --max-num-batched-tokens 512 \
  --long-prefill-token-threshold 128 --kv-cache-memory-bytes 1879048192 \
  --enable-chunked-prefill --no-enable-prefix-caching --no-async-scheduling \
  --load-format safetensors --safetensors-load-strategy lazy --stream-interval 1 \
  --compilation-config '{"mode":0,"cudagraph_mode":"PIECEWISE","cudagraph_capture_sizes":[512]}'
```

For a comparable run, concatenate tokenized documents, repeat to at least 130,816 tokens and use the same three prefixes with `/v1/completions`. The original input corpus is excluded. The first startup required installing a missing dependency before any measured requests. Kernel JIT ran on startup. Worker cleanup and semaphore warnings occurred after serving, with no compute process remaining at the final check.

For offline verification run `python -B verify_sm120.py` from the repository root. It checks the published test records, recomputes medians, validates the cache arithmetic and checks the sampled launch counts. It requires Python 3.10+ and no GPU.
