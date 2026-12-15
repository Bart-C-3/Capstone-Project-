"""Figure 6 of the report: one strong-flag and one weak-flag explanation, quoted word for word.

The texts are read from the saved hard-case runs (results/hard_cases_qwen), not retyped, so the
figure always matches what the system wrote.
Usage: python 19_explanation_figure.py
Writes figures/fig5_example_explanations.png (300 dpi) and .pdf.
"""
import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "fig5_example_explanations"
BLUE, ORANGE, TEXT, TEXT2 = "#257de0", "#f47230", "#191919", "#666666"
PANEL_BG = "#f4f6f9"

# (run, text that identifies the explanation, panel title, accent colour)
EXAMPLES = [
    ("top", "2014-05-21 to 2014-06-17", "Strong flag  ·  score 0.99  ·  labelled thief", ORANGE),
    ("borderline", "similarity score of 0.95", "Weak flag  ·  score 0.42  ·  labelled thief", BLUE),
]
WIDTH_IN, PAD_IN, LINE_IN, WRAP = 6.5, 0.14, 0.168, 98


def find_text(run, key):
    for line in open(ROOT / "results" / "hard_cases_qwen" / run / "explanations.jsonl"):
        rec = json.loads(line)
        if key in rec.get("explanation", ""):
            return rec["explanation"]
    raise SystemExit(f"explanation containing {key!r} not found in {run}")


panels = []
for run, key, title, colour in EXAMPLES:
    lines = textwrap.wrap(f"“{find_text(run, key)}”", WRAP)
    panels.append((title, colour, lines))

heights = [2 * PAD_IN + 0.22 + len(lines) * LINE_IN for _, _, lines in panels]
gap = 0.14
total_h = sum(heights) + gap * (len(panels) - 1)

fig = plt.figure(figsize=(WIDTH_IN, total_h))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, WIDTH_IN)
ax.set_ylim(0, total_h)
ax.axis("off")

top = total_h
for (title, colour, lines), h in zip(panels, heights):
    y0 = top - h
    ax.add_patch(FancyBboxPatch((0.02, y0 + 0.02), WIDTH_IN - 0.04, h - 0.04,
                                boxstyle="round,pad=0,rounding_size=0.08", fc=PANEL_BG, ec="none"))
    ax.add_patch(FancyBboxPatch((PAD_IN + 0.02, top - PAD_IN - 0.13), 0.13, 0.13,
                                boxstyle="round,pad=0,rounding_size=0.03", fc=colour, ec="none"))
    ax.text(PAD_IN + 0.22, top - PAD_IN - 0.065, title, fontsize=9.5, fontweight="bold",
            color=TEXT, va="center", ha="left")
    for i, line in enumerate(lines):
        ax.text(PAD_IN + 0.02, top - PAD_IN - 0.22 - (i + 0.62) * LINE_IN, line, fontsize=8.6,
                color=TEXT, va="baseline", ha="left", style="italic")
    top = y0 - gap

for ext in ("png", "pdf"):
    fig.savefig(f"{OUT}.{ext}", dpi=300)
print("wrote", OUT.with_suffix(".png"))
