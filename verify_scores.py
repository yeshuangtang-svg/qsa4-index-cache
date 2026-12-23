# SPDX-License-Identifier: Apache-2.0
"""Audit paired benchmark counts, timing links and 5080 holdout aggregates."""

import math
from collections import Counter
from statistics import mean

from summarize import read

TASKS = {
    "GPQA Diamond": ("gpqa", "gp", 0, 198),
    "IFBench strict": ("ifbench", "if", 0, 300),
    "IFBench loose": ("ifbench", "if", 0, 300),
    "AA-LCR": ("aalcr", "aa", 1, 100),
}


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def verify_items(machine, items):
    check(len(items) == 598, machine)
    for r in items:
        for col in ("prompt_tokens", "ref_tokens", "nv_tokens"):
            check(int(r[col]) >= 0, (machine, r["item"], col))
        for col in ("ref_trunc", "nv_trunc", "same"):
            check(r[col] in ("0", "1"), (machine, r["item"], col))
        if not r["task"].startswith("ifbench-"):
            check(r["ref_loose"] == r["nv_loose"] == "", r["item"])
    for label, (task, prefix, start, n) in TASKS.items():
        if task == "ifbench":
            task += "-xhigh" if machine == "A800" else "-off"
        group = [r for r in items if r["task"] == task]
        keys = {f"{prefix}-{i:03d}" if prefix == "gp" else f"{prefix}-{i}"
                for i in range(start, start + n)}
        check(len(group) == n and {r["item"] for r in group} == keys, label)
        suffix = "_loose" if label.endswith("loose") else ""
        counts = Counter()
        for r in group:
            pair = (r["ref" + suffix], r["nv" + suffix])
            allowed = {"0", "1", ""} if task == "aalcr" else {"0", "1"}
            check(set(pair) <= allowed, (machine, r["item"], pair))
            if "" not in pair:
                counts[pair] += 1
        both, neither = counts["1", "1"], counts["0", "0"]
        gains, losses = counts["0", "1"], counts["1", "0"]
        scored = sum(counts.values())
        expected, = [x for x in read("benchmarks")
                     if x["machine"] == machine and x["task"] == label]
        actual = (both + losses, both + gains, scored, n - scored)
        check(actual == tuple(int(expected[c]) for c in (
            "reference_hits", "nvfp4_hits", "paired_n", "unjudged_pairs"
        )), (label, actual))
        print(f"{machine:8} {label:15} {actual[0]:3} -> {actual[1]:3} / {scored:3}"
              f"  both={both:3}  neither={neither:3}  gains={gains:2}"
              f"  losses={losses:2}  unresolved={n - scored}")


def verify_timings(a800, rtx):
    batches = read("a800_batches")
    check(len(batches) == 22, "A800 batch count")
    check(sum(bool(r["timing_pair"]) for r in a800) == 88, "A800 timed rows")
    for batch in batches:
        rows = [r for r in a800 if r["timing_pair"] == batch["batch"]]
        check(len(rows) == int(batch["requests"]) == 4, batch["batch"])
        check(all(r["task"] == batch["task"] for r in rows), batch["batch"])
        for source, target in (("ref_tokens", "bf16_output_tokens"),
                               ("nv_tokens", "nvfp4_output_tokens")):
            check(sum(int(r[source]) for r in rows) == int(batch[target]), source)
    paired = read("aalcr_paired_seconds")
    links = {int(r["timing_pair"]): r for r in rtx if r["task"] == "aalcr"}
    check(len(links) == len(paired) == 100, "5080 paired requests")
    for i, row in enumerate(paired, 1):
        check((links[i]["ref_tokens"], links[i]["nv_tokens"]) ==
              (row["b1"], row["a2"]), ("5080", i))


def verify_holdout():
    rows = read("rtx5080_holdout")
    targets = sum(int(r["targets"]) for r in rows)
    check(len(rows) == 102 and targets == 755354, "holdout size")
    stats = {r["arm"]: r for r in read("quality") if r["category"] == "holdout"}
    for arm, field in (("B1", "fp8_nll"), ("A2", "nvfp4_nll")):
        nll = math.fsum(int(r["targets"]) * float(r[field]) for r in rows) / targets
        ppl = math.exp(nll)
        check(math.isclose(ppl, float(stats[arm]["ppl"]), rel_tol=1e-10), arm)
        print(f"5080 {arm} on {targets:,} targets: NLL={nll:.9f}  PPL={ppl:.9f}")
    for field, metric in (("kl", "kl"), ("js", "js"), ("top1_match", "top1")):
        value = mean(float(r[field]) for r in rows)
        check(math.isclose(value, float(stats["A2"][metric]), rel_tol=1e-10), field)
        print(f"Mean {field}: {value:.9f}")


if __name__ == "__main__":
    a800, rtx = read("a800_items"), read("rtx5080_items")
    verify_items("A800", a800)
    verify_items("RTX 5080", rtx)
    verify_timings(a800, rtx)
    verify_holdout()
    print("All published benchmark counts, timing links and holdout checks passed.")
