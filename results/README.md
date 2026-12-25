# How to audit the benchmark results

[Back to the project](../README.md) · [A800 pairs](a800_items.csv) · [RTX 5080 pairs](rtx5080_items.csv) · [RTX 5080 holdout](rtx5080_holdout.csv)

**RTX 5080 on PR commit ff662c7** has two matched-format studies. Each compares FP8 and NVFP4 pooled keys with the indicated main KV format held fixed.

| Main KV | Evidence | Offline audit |
|---|---|---|
| [NVFP4](dual-nvfp4/) | [Cache layout](dual-nvfp4/cache.csv), [18 requests](dual-nvfp4/requests.csv), [598 item pairs](dual-nvfp4/items.csv), [trace counts](dual-nvfp4/trace.csv) | `python -B verify_dual.py` |
| [FP8](sm120/) | [18 requests](sm120/requests.csv), [SM120 tests](sm120/tests.xml), [trace counts](sm120/trace.csv) | `python -B verify_sm120.py` |

The earlier studies below used different protocols and are kept separate from these runs.

Each GPU study covers 598 distinct benchmark items with one reference and one NVFP4-index response per item. IFBench strict and loose use the **same** 300 pairs. The separate 102-document holdout is a teacher-forced evaluation on the 5080.

From the repository root run these offline checks using Python 3.10+ and the standard library.

```sh
python -B verify_scores.py
python -B summarize.py
```

The [score checker](../verify_scores.py) checks item coverage and unique IDs, recomputes paired counts, checks the links to recorded timing rows and recalculates holdout PPL, KL, JS and top-1 agreement. The [timing checker](../summarize.py) separately verifies the fixed and free generation timing summaries. These scripts audit the published measurements. Independent regrading would require the evaluation inputs, answer keys and original generations, which are excluded from this release.

## Paired outcomes

A gain means only NVFP4 passed. A loss means only the reference passed. A missing decision on either side removes the pair from **both** scores. For example, the A800 AA-LCR reference scored 85/97 when counted separately. Removing four reference-only judgments gives 82/93 on the common set.

| Device | Task | Both pass | Both fail | Gain | Loss | Unresolved pairs | Length stops, ref / NVFP4 |
|---|---|---:|---:|---:|---:|---:|---:|
| A800 | GPQA Diamond | 167 | 25 | 4 | 2 | 0 | 3 / 1 |
| A800 | IFBench strict | 118 | 150 | 16 | 16 | 0 | 0 / 1 |
| A800 | IFBench loose | 146 | 126 | 16 | 12 | 0 | 0 / 1 |
| A800 | AA-LCR | 79 | 8 | 3 | 3 | 7 | 0 / 0 |
| RTX 5080 | GPQA Diamond | 117 | 39 | 22 | 20 | 0 | 12 / 11 |
| RTX 5080 | IFBench strict | 50 | 215 | 18 | 17 | 0 | 26 / 18 |
| RTX 5080 | IFBench loose | 65 | 191 | 22 | 22 | 0 | 26 / 18 |
| RTX 5080 | AA-LCR | 53 | 29 | 8 | 8 | 2 | 0 / 0 |

The same net GPQA change of +2 comes from 6 changed correctness decisions on A800 and 42 on the 5080. The scores cannot establish equivalence, and changes cannot all be attributed to index precision. Short prompts can finish before sparse selection matters. Single runs also capture sampling and engine variability.

## How the runs differ

| Setting | A800 | RTX 5080 |
|---|---|---|
| Checkpoint and revision | [nvidia/Qwen4-35B-A3B-NVFP4](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4/tree/00b1f612ea8c24739c2fc38d010d92ce54349e22) (`00b1f612`) | [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4/tree/b5e5f103d0413640b83981af5b9cb932fd0e6d53) (`b5e5f103`) |
| Index reference → candidate | BF16 → NVFP4 emulation on SM80 | FP8 → NVFP4 prototype |
| Main attention KV | BF16 | FP8 |
| Context limit | 393,216 | 131,072 |
| Reasoning effort | xhigh on all three tasks | off on all three tasks |
| Generation | temperature 1.0, top-p 0.95, top-k 20, seed 5080 + item offset, up to 131,072 output tokens | greedy, seed 5080, 2,048-token GPQA and IFBench limit |
| Comparison | separate GPUs and matched input tokens within the pair | same patched runtime for GPQA, stock FP8 versus patched NVFP4 for IFBench and AA-LCR |

**Checkpoint provenance.** Both arms on each GPU loaded the same model weights. The A800 download verified the four NVIDIA weight shards against their published SHA-256 values. The RTX 5080 deployment notes pin the RadixArk revision, and the run logs show the local 11-shard checkpoint. The 5080 logs do not independently verify shard hashes.

| GPU | Full Hugging Face revision |
|---|---|
| A800 | `00b1f612ea8c24739c2fc38d010d92ce54349e22` |
| RTX 5080 | `b5e5f103d0413640b83981af5b9cb932fd0e6d53` |

These are local benchmark runs with different settings from the model card. The SM80 implementation is experimental and outside the SM12x PR. Both studies predate validation on the exact submitted vLLM build.

- **GPQA Diamond** uses a fixed option order within each pair and checks the extracted choice. Parse failures count as incorrect. The A800 scorer reads the final answer after the reasoning section.
- **IFBench** uses the strict and loose all-instructions checks. A result of 1 requires all instructions for that prompt to pass the respective checker.
- **AA-LCR** uses local model decisions. The A800 run uses the dataset scoring template with a greedy local judge. The 5080 uses a fixed local FP8 judge. Seven A800 pairs (three missing reference judgments, four missing candidate judgments) and two 5080 pairs (missing candidate judgments) remain visible. Local judgments may differ from official evaluation.
- A length stop is a flag. The scorer still attempts to grade the answer. No pair is removed just for reaching the length limit.

## Reading the files

| Column | Meaning |
|---|---|
| `task`, `item` | Task and study item key. Join the two arms within one study. Matching keys across studies do not guarantee identical prompts. |
| `prompt_tokens`, `ref_tokens`, `nv_tokens` | Input length and the two generated lengths. |
| `ref`, `nv` | Reference and candidate scores. 1 is pass, 0 is fail, blank is unjudged. IFBench uses strict here. |
| `ref_loose`, `nv_loose` | IFBench loose scores only. |
| `ref_trunc`, `nv_trunc` | 1 when generation stopped at its length limit. |
| `same` | Equal output digests for A800 and 5080 GPQA. Equal token sequences for the other 5080 tasks. Distinct scoring pipelines use different output normalization. |
| `timing_pair` | A800 batch ID in [a800_batches.csv](a800_batches.csv) or 1-based data row in [aalcr_paired_seconds.csv](aalcr_paired_seconds.csv) for 5080 AA-LCR. Blank means no matching public timing record. |

Only 22 A800 batches (88 pairs) passed the peer checks at both measurement boundaries. Their timing is per batch. Do not sum the same batch once per question. All 598 pairs per study remain in the quality audit including shared-GPU runs. Output lengths and builds can affect elapsed time.

For the [holdout](rtx5080_holdout.csv), each record gives an anonymous document number, category, target count, mean negative log likelihood for each arm, last-position KL and JS, and a top-1 match flag. Compute PPL as `exp(sum(targets × mean_nll) / sum(targets))`. Average KL, JS and top-1 agreement equally across documents. The 18 regression documents are excluded from the 102-document holdout.
