# SPDX-License-Identifier: Apache-2.0
"""Recompute SM120 HTTP medians and check the sanitized evidence offline."""

import csv
import math
from pathlib import Path
from statistics import median
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parent / "results" / "sm120"


def read(name):
    with (ROOT / name).open(encoding="ascii", newline="") as f:
        return list(csv.DictReader(f))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    suite = ElementTree.parse(ROOT / "tests.xml").getroot()
    check(all(suite.get(k) == "0" for k in ("errors", "skipped", "failures")), "pytest")
    check(suite.get("tests") == "2" and len(suite) == 2, "test count")
    check({r.get("name") for r in suite} == {"test_prepare", "test_paged_scores"}, "tests")

    rows, stats = read("requests.csv"), read("medians.csv")
    check(len(rows) == 18 and len(stats) == 6, "unexpected request count")
    fields = ("ttft_ms", "prefill_tps", "decode_tps", "tpot_ms", "e2e_ms")
    for n in ("2048", "32768", "130816"):
        elapsed = {}
        group = [r for r in rows if r["input_tokens"] == n]
        for arm in ("FP8", "NVFP4"):
            runs = [r for r in group if r["index_k"] == arm]
            check(sorted(r["trial"] for r in runs) == ["1", "2", "3"], (n, arm))
            for r in runs:
                check(r["output_tokens"] == "256" and r["preemptions"] == "0", r)
                check(math.isclose(float(r["decode_tps"]) * float(r["tpot_ms"]),
                                   1000, rel_tol=1e-6), r)
                check(math.isclose(float(r["prefill_tps"]) * float(r["ttft_ms"]),
                                   int(n) * 1000, rel_tol=1e-6), r)
            summary, = [s for s in stats if s["index_k"] == arm and s["input_tokens"] == n]
            check(int(summary["requests"]) == len(runs), "summary count")
            for field in fields:
                value = median(float(r[field]) for r in runs)
                check(abs(value - float(summary[field])) < 0.0001, (n, arm, field))
            peak = max(int(r["peak_board_mib"]) for r in runs)
            check(peak == int(summary["peak_board_mib"]), "board peak")
            elapsed[arm] = median(float(r["e2e_ms"]) for r in runs) / 1000
        change = 100 * (elapsed["NVFP4"] / elapsed["FP8"] - 1)
        unique = len({r["output_group"] for r in group})
        check(unique == (6 if n == "2048" else 1), "output group count")
        print(f"{n} + 256: {elapsed['FP8']:.3f} -> {elapsed['NVFP4']:.3f} s, "
              f"{change:+.2f}%, {unique} distinct outputs across six trials")

    cache = read("cache.csv")
    check(len(cache) == 2, "cache count")
    for arm, pages, width in (("FP8", 84, 128), ("NVFP4", 85, 72)):
        row, = [r for r in cache if r["index_k"] == arm]
        shape = tuple(int(row[k]) for k in ("pages", "layers", "keys_per_page", "bytes_per_key"))
        check(shape == (pages, 10, 528, width), shape)
        size = math.prod(shape)
        check(size == int(row["index_bytes"]), "index bytes")
        print(f"{arm}: {size / 2**20:.2f} MiB at {pages} pages, "
              f"{size * 69 / pages / 2**20:.2f} MiB normalized to 69 pages")
    trace = read("trace.csv")
    check(len(trace) == 2 and {t["phase"] for t in trace} == {"prefill", "decode"}, "trace")
    for t in trace:
        check(t["graph_launches"] == "42", t)
        check(all(t[k] == "10" for k in ("prepare", "score_launches", "topk", "sparse_attention")), t)
    print("SM120 evidence verified: 2 test records, 18 HTTP requests, cache and trace summaries.")


if __name__ == "__main__":
    main()
