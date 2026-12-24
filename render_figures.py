# SPDX-License-Identifier: Apache-2.0
"""Rebuild the README diagrams with Python's standard library."""

from collections import defaultdict
from html import escape
from math import log2
from pathlib import Path
from statistics import median

from summarize import changes, read

OUT = Path(__file__).resolve().parent / "figures"
INK, SUB, GRID = "#11273e", "#435d72", "#d9e3eb"
TEAL, BLUE, GOLD = "#00786e", "#395ac4", "#a04c0b"


class Figure:
    def __init__(self, height, name, title):
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 {height}"'
            f' width="1080" height="{height}" role="img" aria-labelledby="title">',
            f'<title id="title">{escape(title)}</title>',
            '<g font-family="Arial,Helvetica,sans-serif">',
        ]
        self.box(0, 0, 1080, height, "#f5f8fb")
        self.text(36, 37, name, 16, TEAL, bold=True)
        self.text(36, 78, title, 30, bold=True)

    def box(self, x, y, width, height, fill, radius=0):
        self.parts.append(
            f'<rect x="{x}" y="{y}" width="{width}" height="{height}"'
            f' fill="{fill}" rx="{radius}"/>'
        )

    def text(self, x, y, label, size=18, color=INK, anchor="start", bold=False):
        weight = 700 if bold else 400
        self.parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}"'
            f' text-anchor="{anchor}" font-weight="{weight}">{escape(label)}</text>'
        )

    def line(self, x1, y1, x2, y2, color=GRID, width=1, dash="none"):
        self.parts.append(
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}"'
            f' stroke-width="{width}" stroke-dasharray="{dash}"/>'
        )

    def save(self, filename):
        OUT.mkdir(exist_ok=True)
        (OUT / filename).write_bytes(("\n".join(self.parts) + "\n</g></svg>\n").encode())


def pipeline():
    f = Figure(408, "01    /    QSA INDEXER", "From four tokens to one 72-byte index key")
    for x, label in [(36, "1   Pool"), (288, "2   Group"), (540, "3   Quantize"), (792, "4   Pack")]:
        f.box(x, 105, 231, 183, "white", 12)
        f.text(x + 16, 138, label, 22, bold=True)
        if x < 792:
            f.text(x + 241, 205, "→", 23, SUB, "middle", True)
    for i in range(4):
        f.box(54 + i * 50, 164, 43, 38, "#e4edff", 5)
        f.text(75 + i * 50, 190, f"t{i}", 18, BLUE, "middle", True)
    for i in range(8):
        f.box(306 + 25 * i, 164, 20, 38, TEAL if i == 0 else "#9adcd3", 3)
    for i, scale in enumerate(["0.8", "0.9", "1", "1.1", "1.5"]):
        f.box(555 + 41 * i, 164, 36, 38, "#e4edff", 4)
        f.text(573 + 41 * i, 189, scale, 16, BLUE, "middle", True)
    f.box(810, 164, 176, 38, TEAL, 4)
    f.box(988, 164, 22, 38, BLUE, 3)
    f.text(898, 190, "64 B", 18, "white", "middle", True)
    for x, a, b in [
        (52, "4 tokens → 1 key", "128 dimensions"),
        (304, "8 groups of 16", "1 scale per group"),
        (556, "Base = max |x| / 6", "Minimize error"),
        (808, "64 B of FP4 values", "+ 8 B of FP8 scales"),
    ]:
        f.text(x, 239, a, 19, bold=True)
        f.text(x, 265, b, 18, SUB)
    f.box(36, 308, 1008, 78, INK, 12)
    f.text(56, 340, "Prefill & decode", 20, "white", bold=True)
    f.text(249, 340, "Unpack keys in Triton  →  score with FP8 queries  →  select blocks", 20, "#b8f5e9")
    f.text(56, 368, "Model weights, unpooled keys and the main attention KV cache keep their original precision.", 18, "white")
    f.save("quantization.svg")


def memory():
    f = Figure(385, "02    /    EQUAL CAPACITY", "Memory for pooled index keys")
    pages = {r["tag"]: float(r["index_pages"]) for r in read("prefix_capacity")}
    rows = 1024 * 272 * 10
    for x, gpu, ref, note, a, b in [
        (36, "RTX 5080", "FP8", "69 pages · 128K context",
         pages["m131072_B1"], pages["m131072_A2"]),
        (550, "A800", "BF16", "1,024 blocks · SM80 emulation",
         rows * 256 / 2**20, rows * 72 / 2**20),
    ]:
        f.box(x, 102, 494, 221, "white", 12)
        f.text(x + 20, 138, gpu, 23, bold=True)
        f.text(x + 20, 166, note, 18, SUB)
        for y, name, amount, color in [(191, ref, a, BLUE), (230, "NVFP4", b, TEAL)]:
            f.text(x + 20, y + 18, name, 18, color, bold=True)
            f.box(x + 108, y, 235, 21, "#edf1f6", 3)
            f.box(x + 108, y, round(235 * amount / a, 3), 21, color, 3)
            f.text(x + 472, y + 18, f"{amount:.2f} MiB", 18, INK, "end", True)
        f.text(x + 20, 296, f"{a-b:.2f} MiB saved   /   {100*(a-b)/a:.2f}% smaller", 21, TEAL, bold=True)
    f.text(36, 361, "Each panel scales to its own reference. Savings apply only to the pooled keys. Values round independently.", 18, SUB)
    f.save("memory.svg")


def latency():
    f = Figure(478, "03    /    RTX 5080     ·     FREE GENERATION", "Decode time change against FP8 in the same build")
    f.text(36, 109, "Median of paired changes in ms/token. Positive means slower. Each point represents 10 or 20 pairs.", 18, SUB)
    groups = defaultdict(list)
    for row in read("performance_free"):
        if row["series"].startswith("perf"):
            groups[tuple(map(int, row["case"].split("x")))].append(row)
    for x, length, color in [(36, 256, TEAL), (550, 1024, BLUE)]:
        f.box(x, 132, 494, 284, "white", 12)
        f.text(x + 20, 164, f"{length:,} output tokens", 20, bold=True)
        left, right = x + 75, x + 443
        for value in [-1, 0, 1, 2, 3]:
            y = 322 - value * 43
            ink = GOLD if value == 2 else SUB
            f.text(left - 14, y + 6, f"{value}%", 16, ink, "end")
            f.line(left, y, right, y, GOLD if value == 2 else SUB if value == 0 else GRID,
                   1.5 if value == 0 else 1, "6 4" if value == 2 else "none")
        points = []
        for (prompt, output), pairs in sorted(groups.items()):
            if output != length:
                continue
            delta = median(changes(pairs, "fp8_decode", "nv4_decode"))
            px = round(left + (right - left) * log2(prompt / 2048) / 6, 2)
            py = round(322 - delta * 43, 2)
            if points:
                f.line(*points[-1][:2], px, py, color, 3)
            points.append((px, py, prompt, delta))
        for px, py, prompt, delta in points:
            f.box(px - 5, py - 5, 10, 10, color, 5)
            dx, dy = {
                (2048, 256): (41, 3),
                (8192, 256): (0, 25),
                (16384, 256): (0, -16),
                (32768, 256): (31, -15),
                (65536, 256): (0, -18),
                (2048, 1024): (42, 4),
            }.get((prompt, output), (0, -14))
            f.box(px + dx - 31, py + dy - 14, 62, 19, "white", 3)
            f.text(px + dx, py + dy, f"{delta:+.2f}%", 16, color, "middle", True)
            f.text(px, 396, f"{prompt/1024:g}K", 16, SUB, "middle")
    f.text(36, 452, "Input tokens (log scale, 1K = 1,024)     ·     Dashed line = +2% regression threshold", 18, SUB)
    f.save("decode.svg")


if __name__ == "__main__":
    pipeline()
    memory()
    latency()
