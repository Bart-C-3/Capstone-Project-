"""Figure: system diagram of the hybrid detector (one IEEE column wide). PNG 300 dpi + PDF."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from pathlib import Path

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, GREY = "#191919", "#666666"
OUT = Path(__file__).resolve().parent.parent / "figures"

fig, ax = plt.subplots(figsize=(3.5, 4.6))
ax.set_xlim(0, 10.4); ax.set_ylim(-0.25, 13.2); ax.axis("off")

def box(x, y, w, h, text, edge, fill="white", bold=False, size=7.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.25",
                                lw=1.3, ec=edge, fc=fill))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=TEXT,
            weight="bold" if bold else "normal", linespacing=1.15)

def arrow(x1, y1, x2, y2, label=None, lx=0, ly=0):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.0, shrinkA=0, shrinkB=0))
    if label:
        ax.text((x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly, label, fontsize=6.3, color=GREY, ha="center", va="center")

box(2.0, 12.0, 6.0, 1.0, "Smart-meter data\n(1,034 daily kWh readings per customer)", GREY)
box(0.3, 10.0, 4.4, 1.3, "Weekly CNN-LSTM\nreads the usage curve", ORANGE)
box(5.3, 10.0, 4.4, 1.3, "LightGBM\nreads ~60 summary features", AQUA)
box(2.0, 8.3, 6.0, 1.0, "Average score → theft decision\n(threshold set on validation data)", BLUE, bold=True)
box(0.6, 6.1, 8.8, 1.5, "Evidence for each flag\n• most influential 4-week period (LSTM)\n• unusual features (LightGBM)  • flag strength", GREY, size=6.9)
box(2.0, 4.5, 6.0, 0.9, "Plain fact sentences", GREY)
box(2.0, 2.9, 6.0, 0.9, "LLM narrator (Qwen2.5-1.5B)", BLUE, bold=True)
box(2.0, 1.3, 6.0, 0.9, "Guardrails: numbers, labels,\ncomparisons, wording", GREY, size=6.9)
box(0.3, 0.0, 4.2, 0.8, "Explanation", BLUE, fill="#eaf2fc", bold=True)
box(5.5, 0.0, 4.2, 0.8, "Template explanation", GREY, fill="#f2f2f2")

arrow(4.0, 12.0, 2.5, 11.3); arrow(6.0, 12.0, 7.5, 11.3)
arrow(2.5, 10.0, 4.0, 9.3); arrow(7.5, 10.0, 6.0, 9.3)
arrow(5.0, 8.3, 5.0, 7.6); arrow(5.0, 6.1, 5.0, 5.4); arrow(5.0, 4.5, 5.0, 3.8); arrow(5.0, 2.9, 5.0, 2.2)
arrow(3.6, 1.3, 2.4, 0.8, "pass", lx=-0.55, ly=0.05)
arrow(6.4, 1.3, 7.6, 0.8, "fail twice", lx=0.95, ly=0.05)
ax.annotate("", xy=(8.0, 3.35), xytext=(8.0, 1.75),
            arrowprops=dict(arrowstyle="-|>", color=GREY, lw=0.9, connectionstyle="arc3,rad=0.9"))
ax.text(9.65, 2.55, "retry with\nreasons", fontsize=6.0, color=GREY, ha="center", va="center")
ax.text(9.9, 8.8, "decides", fontsize=6.3, color=BLUE, ha="right", style="italic")
ax.text(9.9, 3.35, "explains only", fontsize=6.3, color=BLUE, ha="right", style="italic")
fig.tight_layout(pad=0.1)
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"fig0_system_diagram.{ext}", dpi=300, bbox_inches="tight")
print("written", OUT / "fig0_system_diagram.png")
