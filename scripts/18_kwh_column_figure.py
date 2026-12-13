"""Column-width (3.5 in) version of the kWh example figure for the IEEE two-column layout.

Same customers and run as fig1_kwh_examples (seed-42 run). The thief's most suspicious
period comes from 12_explain_hybrid.py's evidence for that customer.
Usage: python 18_kwh_column_figure.py [path/to/data.csv]
"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "data.csv"
PRED = ROOT / "results" / "raw" / "D_cnnlstm_minmax" / "ensemble" / "test_predictions.csv"
HONEST, THIEF = "191E679245C5B72F76181AAE538DF914", "DCA2435A43810553D8E4CBA5FED69987"
PERIOD = ("2016-07-13", "2016-08-09", 64.0, 25.4)        # from the evidence JSON for THIEF
BLUE, ORANGE, TEXT, TEXT2, GRID, NEUTRAL = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6", "#9a9a9a"
plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 7.8, "axes.edgecolor": NEUTRAL, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})

df = pd.read_csv(DATA).drop_duplicates(subset=["CONS_NO"]).set_index("CONS_NO")
cols = [c for c in df.columns if c != "FLAG"]
dates = pd.to_datetime(cols)
order = sorted(range(len(cols)), key=lambda i: dates[i])
cols, dates = [cols[i] for i in order], dates[order]
pred = pd.read_csv(PRED, dtype={"CONS_NO": str}).set_index("CONS_NO").theft_probability

fig, axes = plt.subplots(2, 1, figsize=(3.5, 3.9), sharex=True)
for ax, cid, colour, title in ((axes[0], HONEST, BLUE, f"Honest customer: score {pred[HONEST]:.2f}, not flagged"),
                               (axes[1], THIEF, ORANGE, f"Labelled thief: score {pred[THIEF]:.2f}, strong flag")):
    y = pd.Series(df.loc[cid, cols].to_numpy(float), index=dates)
    ax.plot(y.index, y.values, color=NEUTRAL, lw=0.4, alpha=0.6, label="daily")
    ax.plot(y.index, y.rolling(7, min_periods=4).mean(), color=colour, lw=1.2, label="7-day average")
    miss = int(y.isna().sum())
    ax.set_title(f"{title} ({miss} missing day{'' if miss == 1 else 's'})", loc="left", color=TEXT)
    ax.set_ylabel("kWh per day", color=TEXT)
    ax.set_ylim(bottom=0)
axes[0].legend(loc="upper left", fontsize=6.5, ncol=2, handlelength=1.6)
s, e = pd.Timestamp(PERIOD[0]), pd.Timestamp(PERIOD[1])
ax = axes[1]
ax.axvspan(s, e, color=ORANGE, alpha=0.18, lw=0)
top = ax.get_ylim()[1]
ax.annotate(f"most suspicious period\n{PERIOD[0]} to {PERIOD[1]}\n{PERIOD[2]:.1f} vs usual {PERIOD[3]:.1f} kWh/day",
            xy=(s, top * 0.72), xytext=(pd.Timestamp("2015-01-15"), top * 0.95), fontsize=6.5, color=TEXT,
            va="top", arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.6))
ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1]))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
fig.tight_layout(h_pad=0.6)
out = ROOT / "figures" / "fig1_kwh_examples_column"
for ext in ("png", "pdf"):
    fig.savefig(f"{out}.{ext}", dpi=300, bbox_inches="tight")
print("written", f"{out}.png")
