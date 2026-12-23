# SPDX-License-Identifier: Apache-2.0
"""Recompute paired medians from the published observations. Standard library only."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent / "results"


def read(name):
    with (ROOT / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def changes(rows, base, candidate):
    return [100 * (float(r[candidate]) / float(r[base]) - 1) for r in rows]


def main():
    print("A800: NVIDIA NVFP4 weights, separate SM80 emulation")
    for width in (256, 72):
        print(f"{width} B/key: {1024 * 272 * 10 * width / 2**20:.2f} MiB")
    batches = defaultdict(list)
    for r in read("a800_batches"):
        batches[r["task"]].append(r)
    for task, rows in batches.items():
        z = changes(rows, "bf16_sec", "nvfp4_sec")
        print(f"{task}: {len(z)} batches, elapsed change {median(z):+.2f}%")
    print("Different output lengths. No causal inference about kernel speed.")

    print("\nRTX 5080: FP8 vs packed index, RadixArk NVFP4 weights")
    mem = read("prefix_capacity")
    for r in mem:
        print(f"{r['tag']}: {float(r['pool']):.3f} MiB in shared pool")
    quality = {
        r["arm"]: float(r["ppl"]) for r in read("quality") if r["category"] == "holdout"
    }
    print(f"Holdout PPL: {quality['B1']:.6f} -> {quality['A2']:.6f}")
    paired = changes(
        read("aalcr_paired_seconds"), "b1_elapsed_batch", "a2_elapsed_batch"
    )
    print(
        f"AA-LCR vs stock: {median(paired):+.2f}%, "
        f"{sum(x > 0 for x in paired)}/{len(paired)} slower"
    )

    reference = {
        (r["series"], r["case"], r["protocol"], r["metric"]): r
        for r in read("noninferiority")
    }
    print("\nRTX 5080 within patched runtime. Positive values mean slower.")
    for protocol in ("fixed", "free"):
        groups = defaultdict(list)
        for r in read("performance_" + protocol):
            groups[r["series"], r["case"]].append(r)
        for key, rows in sorted(groups.items()):
            for metric in ("prefill", "decode", "p95", "total"):
                values = changes(rows, "fp8_" + metric, "nv4_" + metric)
                ref = reference[key + (protocol, metric)]
                if (
                    len(values) != int(ref["pairs"])
                    or abs(median(values) - float(ref["regression"])) > 1e-5
                ):
                    raise ValueError((key, protocol, metric))
                if metric == "decode":
                    print(
                        *key,
                        protocol,
                        len(rows),
                        f"{median(values):+.3f}%",
                        ref["verdict"],
                    )
    print("All timing medians agree with the archived summary.")


if __name__ == "__main__":
    main()
