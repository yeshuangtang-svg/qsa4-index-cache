# SPDX-License-Identifier: Apache-2.0
"""Audit the RTX 5080 NVFP4 main KV comparison with the standard library."""

import csv
from math import isclose
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent / "results" / "dual-nvfp4"
FORMATS = ("FP8", "NVFP4")


def read(filename):
    with (ROOT / filename).open(encoding="ascii", newline="") as f:
        return list(csv.DictReader(f))


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def memory():
    rows = read("cache.csv")
    check(len(rows) == 4, "four configurations")
    previous = {r["index_k"]: r for r in read("../sm120/cache.csv")}
    for main in FORMATS:
        totals, slots = [], []
        for index in FORMATS:
            r, = [r for r in rows if (r["main_kv"], r["index_k"]) == (main, index)]
            key = 128 if index == "FP8" else 72
            stride = 1024 if main == "FP8" else 576
            check(int(r["bytes_per_key"]) == key, "key size")
            check(int(r["main_bytes_per_token_per_layer"]) == stride, "main stride")
            check(int(r["layers"]) == 10 and int(r["keys_per_page"]) == 528, "layout")
            index_page = 10 * 528 * key / 2**20
            page = index_page + 10 * 2112 * stride / 2**20
            pages = int(r["pages"])
            check(isclose(float(r["index_69_mib"]), 69 * index_page), "index MiB")
            check(isclose(float(r["normalized_69_mib"]), 69 * page), "pool MiB")
            check(isclose(float(r["pool_mib"]), pages * page), "allocated MiB")
            check(pages * page <= 1792 < (pages + 1) * page, "page budget")
            if main == "FP8":
                for k in ("pages", "pool_mib", "capacity_tokens"):
                    check(float(r[k]) == float(previous[index][k]), k)
            totals.append(69 * page)
            slots.append(int(r["capacity_tokens"]))
        print(f"{main} main KV: {totals[0] - totals[1]:.2f} MiB saved at 69 pages "
              f"({100 * (1 - totals[1] / totals[0]):.2f}%), "
              f"{slots[1] - slots[0]:,} more reported slots "
              f"({100 * (slots[1] / slots[0] - 1):.2f}%)")


def serving():
    rows, summaries = read("requests.csv"), read("medians.csv")
    check(len(rows) == 18 and len(summaries) == 6, "measurement counts")
    for n in ("2048", "32768", "130816"):
        group = [r for r in rows if r["input_tokens"] == n]
        check(len({r["output_group"] for r in group}) == (6 if n == "2048" else 1), n)
        for index in FORMATS:
            trials = [r for r in group if r["index_k"] == index]
            check(sorted(r["trial"] for r in trials) == ["1", "2", "3"], "trials")
            stat, = [s for s in summaries if s["input_tokens"] == n and s["index_k"] == index]
            check(int(stat["requests"]) == len(trials), "sample size")
            for r in trials:
                check(r["output_tokens"] == "256" and r["preemptions"] == "0", "request")
                check(isclose(float(r["decode_tps"]) * float(r["tpot_ms"]), 1000,
                              rel_tol=1e-7), "decode rate")
                check(isclose(float(r["prefill_tps"]) * float(r["ttft_ms"]),
                              1000 * int(n), rel_tol=1e-7), "input rate")
            for k in ("ttft_ms", "prefill_tps", "decode_tps", "tpot_ms", "e2e_ms"):
                v = median(float(r[k]) for r in trials)
                check(abs(v - float(stat[k])) < 0.000051, (n, index, k))
            check(max(int(r["peak_board_mib"]) for r in trials)
                  == int(stat["peak_board_mib"]), "peak")
    trace = read("trace.csv")
    check(sorted(r["phase"] for r in trace) == ["decode", "prefill"], "phases")
    for r in trace:
        check(int(r["graph_launches"]) == 42, "graph launches")
        for k in ("prepare", "paged_score", "nvfp4_splitk"):
            check(int(r[k]) == 10, k)
        check(int(r["merge_splitk"]) == (10 if r["phase"] == "decode" else 0), "merge")
    print("18 HTTP requests, six medians per timing metric and two trace samples verified")


def quality():
    items, metrics = read("items.csv"), read("quality.csv")
    counts = {"correct": 198, "strict": 300, "loose": 300, "judge": 100}
    check(len(items) == sum(counts.values()), "item count")
    check(len({(r["task"], r["pair"]) for r in items}) == 598, "distinct pairs")
    check(sorted(r["metric"] for r in metrics) == sorted(counts), "metrics")
    for s in metrics:
        m = s["metric"]
        group = [r for r in items if r["task"] == s["task"] and r["metric"] == m]
        check(len(group) == len({r["pair"] for r in group}) == counts[m], m)
        check(all(r[k] in ("0", "1", "") for r in group
                  for k in ("fp8_correct", "nvfp4_correct")), m)
        valid = [r for r in group if r["fp8_correct"] and r["nvfp4_correct"]]
        x = [int(r["fp8_correct"]) for r in valid]
        y = [int(r["nvfp4_correct"]) for r in valid]
        check(len(x) == int(s["matched"]), m)
        check(sum(x) == int(s["fp8_hits"]) and sum(y) == int(s["nvfp4_hits"]), m)
        check(sum(b > a for a, b in zip(x, y)) == int(s["nvfp4_wins"]), m)
        check(sum(b < a for a, b in zip(x, y)) == int(s["nvfp4_losses"]), m)
        delta = 100 * (sum(y) - sum(x)) / len(x)
        check(abs(delta - float(s["delta_pp"])) < 0.00051, m)
        if m == "correct":
            for arm, expected in (("fp8", 9), ("nvfp4", 17)):
                check(sum(int(r[arm + "_at_limit"]) for r in group) == expected, arm)
        if m == "judge":
            check([sum(r[k] == "" for r in group)
                   for k in ("fp8_correct", "nvfp4_correct")] == [4, 1], m)
        print(f"{s['task']} {m}: {sum(x)} -> {sum(y)} on {len(x)} matched pairs")


if __name__ == "__main__":
    memory()
    serving()
    quality()
