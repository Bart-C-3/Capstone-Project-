"""
Figures for the capstone report
===============================
Makes print-ready figures (PNG at 300 dpi + PDF) from the project's saved results:

  fig1_kwh_examples   daily use of one honest customer and one labelled thief,
                      with the thief's most suspicious period (occlusion) shaded
  fig2_scaling        why v1 collapsed: column Min-Max squashes almost every value
  fig3_roc            ROC curves: ensemble vs CNN-LSTM vs LightGBM (seed 42 test set)
  fig4_confusion      confusion matrix of the ensemble at its validation-tuned threshold

Colours: the first three slots of a colour-blind-checked palette (blue, orange,
aqua); every series also has its own line style and a text label, so the figures
work in black-and-white print.

Usage: python 16_make_figures.py [--run-dir data/lstm-hybrid-v2/raw/<run>] [--out figures]
Needs: matplotlib, plus the run folder from 11_ / 14_ (and 12_ evidence for fig 1).
"""

import argparse
import importlib.util
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_RUN = SCRIPT_DIR / "data" / "lstm-hybrid-v2" / "raw" / "D_cnnlstm_minmax"
THIEF_ID = "DCA2435A43810553D8E4CBA5FED69987"
HONEST_ID = "191E679245C5B72F76181AAE538DF914"

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#9a9a9a"
BLUE_RAMP = ["#eaf2fc", "#b9d4f5", "#7fb0ec", "#3f88e3", "#1f5fae"]   # light -> dark, one hue

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": NEUTRAL, "axes.labelcolor": TEXT, "axes.titlecolor": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
})


def load_v2():
    spec = importlib.util.spec_from_file_location("detector_v2", SCRIPT_DIR / "11_train_lstm_detector_v2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)
    print(f"  wrote {out / name}.png/.pdf")


# ─────────────────────────────────────────────
def fig1_kwh_examples(v2, run, out):
    df = pd.read_csv(v2.find_file("data/data.csv", "data.csv")).drop_duplicates(subset=["CONS_NO"])
    df = df.set_index("CONS_NO")
    cols = v2.sorted_date_cols(df.columns)
    dates = pd.to_datetime(cols)
    preds = pd.read_csv(run / "ensemble" / "test_predictions.csv", dtype={"CONS_NO": str}).set_index("CONS_NO")
    ev = json.loads((run / "explanations" / "evidence" / f"{THIEF_ID}.json").read_text())
    period = ev["suspicious_periods"][0]

    fig, axes = plt.subplots(2, 1, figsize=(6.5, 4.2), sharex=True)
    specs = [
        (HONEST_ID, BLUE, "-", f"Honest customer (ensemble score {preds.loc[HONEST_ID, 'theft_probability']:.2f}, not flagged)"),
        (THIEF_ID, ORANGE, "-", f"Labelled thief (ensemble score {preds.loc[THIEF_ID, 'theft_probability']:.2f}, "
                                f"{ev['flag_strength']} flag)"),
    ]
    for ax, (cid, colour, ls, title) in zip(axes, specs):
        y = pd.Series(df.loc[cid, cols].to_numpy(float), index=dates)
        ax.plot(y.index, y.values, color=NEUTRAL, lw=0.5, alpha=0.6, label="daily reading")
        ax.plot(y.index, y.rolling(7, min_periods=4).mean(), color=colour, lw=1.6, ls=ls, label="7-day average")
        miss = int(y.isna().sum())
        ax.set_title(f"{title}; {miss} missing day{'s' if miss != 1 else ''}", loc="left")
        ax.set_ylabel("kWh per day")
        ax.set_ylim(bottom=0)
    ax = axes[1]
    s, e = pd.Timestamp(period["start_date"]), pd.Timestamp(period["end_date"])
    ax.axvspan(s, e, color=ORANGE, alpha=0.15, lw=0)
    ymax = ax.get_ylim()[1]
    ax.annotate(f"most suspicious period\n{period['start_date']} to {period['end_date']}\n"
                f"{period['average daily use in this period (kWh)']:.1f} vs usual "
                f"{period[chr(99) + 'ustomer' + chr(39) + 's overall average daily use (kWh)']:.1f} kWh/day",
                xy=(s, ymax * 0.70), xytext=(pd.Timestamp("2015-09-15"), ymax * 0.92),
                fontsize=8, color=TEXT, ha="left", va="top",
                arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.8))
    axes[0].legend(loc="upper left", fontsize=8, ncol=2)
    axes[1].xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.text(0.0, -0.04, "SGCC data, 2014-01-01 to 2016-10-31. Each panel has its own kWh scale; gaps are missing "
             "readings.\nShaded window: the 4-week period whose removal lowers the LSTM's theft score most.",
             fontsize=7.5, color=TEXT2)
    fig.tight_layout()
    save(fig, out, "fig1_kwh_examples")


# ─────────────────────────────────────────────
def fig2_scaling(v2, out):
    ids, X, M, y, cols = v2.load_raw(v2.find_file("data/data.csv", "data.csv"))
    i_tr, _, _ = v2._split(y)
    Xt = X[i_tr]                       # training customers: the range the scaler was fitted on
    lo, hi = Xt.min(0), Xt.max(0)
    rng = np.where(hi - lo == 0, 1.0, hi - lo)
    mm = (2 * (Xt - lo) / rng - 1).ravel()
    L = np.log1p(np.clip(Xt, 0, None))
    lg = ((L - L.mean()) / L.std()).ravel()
    share = float(np.mean(mm <= -0.95))
    print(f"  training max {Xt.max():,.0f} kWh, squashed share {share:.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.6))
    for ax, vals, colour, title, xl in (
        (axes[0], mm, ORANGE, "Column-wise Min-Max to [-1, 1] (v1)", "scaled value"),
        (axes[1], lg, BLUE, "log(1 + kWh), standardised", "scaled value"),
    ):
        w = np.ones_like(vals) * 100 / len(vals)
        ax.hist(vals, bins=np.linspace(-1, 1, 41) if colour == ORANGE else 60, weights=w,
                color=colour, edgecolor="white", linewidth=0.4)
        ax.set_title(title, loc="left")
        ax.set_xlabel(xl)
        ax.set_ylabel("% of all readings")
    top = axes[0].get_ylim()[1]
    axes[0].annotate(f"{100 * share:.1f}% of readings\nbetween -1.00 and -0.95", xy=(-0.93, top * 0.93),
                     xytext=(-0.35, top * 0.70), fontsize=8,
                     arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.8))
    axes[1].annotate("days with zero use", xy=(lg.min() + 0.1, axes[1].get_ylim()[1] * 0.95),
                     xytext=(2.2, axes[1].get_ylim()[1] * 0.80), fontsize=8,
                     arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.8))
    fig.text(0.0, -0.04, f"All daily readings of the {len(i_tr):,} training customers (scalers fitted on them). "
             f"Largest single reading: {Xt.max():,.0f} kWh.", fontsize=7.5, color=TEXT2)
    fig.tight_layout()
    save(fig, out, "fig2_scaling")
    return share


# ─────────────────────────────────────────────
def fig3_roc(run, out):
    tp = pd.read_csv(run / "ensemble" / "test_predictions.csv")
    cfg = json.loads((run / "ensemble" / "ensemble_config.json").read_text())
    y = tp.true_label.to_numpy()
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    ax.plot([0, 1], [0, 1], color=NEUTRAL, lw=1, ls=(0, (2, 2)))
    ax.text(0.62, 0.55, "chance", color=TEXT2, fontsize=8, rotation=40)
    aucs = {}
    for col, colour, ls, name in (("theft_probability", BLUE, "-", "Ensemble"),
                                  ("lstm_probability", ORANGE, "--", "CNN-LSTM"),
                                  ("gbm_probability", AQUA, ":", "LightGBM")):
        fpr, tpr, _ = roc_curve(y, tp[col])
        aucs[name] = roc_auc_score(y, tp[col])
        ax.plot(fpr, tpr, color=colour, lw=2, ls=ls, label=f"{name}  (AUC {aucs[name]:.3f})")
    pred = (tp.theft_probability >= cfg["threshold"]).astype(int)
    tn, fp, fn, tpos = confusion_matrix(y, pred).ravel()
    ax.plot(fp / (fp + tn), tpos / (tpos + fn), "o", ms=8, color=BLUE, mec="white", mew=1.5)
    ax.annotate("ensemble at its\nchosen threshold", xy=(fp / (fp + tn), tpos / (tpos + fn)),
                xytext=(0.33, 0.42), fontsize=8, arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.8))
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.set_aspect("equal")
    ax.legend(loc="lower right", fontsize=8, handlelength=2.6)
    ax.set_title("ROC curves, test set (1,446 customers)", loc="left")
    fig.tight_layout()
    save(fig, out, "fig3_roc")
    return aucs


# ─────────────────────────────────────────────
def fig4_confusion(run, out):
    tp = pd.read_csv(run / "ensemble" / "test_predictions.csv")
    cfg = json.loads((run / "ensemble" / "ensemble_config.json").read_text())
    y = tp.true_label.to_numpy()
    pred = (tp.theft_probability >= cfg["threshold"]).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    ax.grid(False)
    vmax = cm.max()
    names = [["true negative", "false positive"], ["false negative", "true positive"]]
    for i in range(2):
        for j in range(2):
            v = cm[i, j]
            step = min(int(v / vmax * (len(BLUE_RAMP) - 1) + 0.5), len(BLUE_RAMP) - 1)
            fill = BLUE_RAMP[step]
            ax.add_patch(plt.Rectangle((j, 1 - i), 1, 1, facecolor=fill, edgecolor="white", lw=2))
            ink = "white" if step >= 3 else TEXT
            ax.text(j + 0.5, 1 - i + 0.58, f"{v}", ha="center", va="center", fontsize=14, color=ink, weight="bold")
            ax.text(j + 0.5, 1 - i + 0.33, f"{names[i][j]}\n{100 * v / cm[i].sum():.0f}% of row",
                    ha="center", va="center", fontsize=7.5, color=ink)
    ax.set_xlim(0, 2)
    ax.set_ylim(0, 2)
    ax.set_xticks([0.5, 1.5], ["predicted honest", "predicted theft"])
    ax.set_yticks([1.5, 0.5], ["actually honest", "actually theft"])
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    acc = (cm[0, 0] + cm[1, 1]) / cm.sum()
    prec = cm[1, 1] / cm[:, 1].sum()
    rec = cm[1, 1] / cm[1].sum()
    f1 = 2 * prec * rec / (prec + rec)
    ax.set_title(f"Ensemble, threshold {cfg['threshold']:.2f}", loc="left")
    fig.text(0.02, -0.03, f"accuracy {acc:.3f} · precision {prec:.3f} · recall {rec:.3f} · F1 {f1:.3f}",
             fontsize=8, color=TEXT2)
    fig.tight_layout()
    save(fig, out, "fig4_confusion")
    return cm, f1


def main():
    ap = argparse.ArgumentParser(description="Make report figures")
    ap.add_argument("--run-dir", default=str(DEFAULT_RUN))
    ap.add_argument("--out", default=str(SCRIPT_DIR / "figures"))
    args = ap.parse_args()
    run, out = Path(args.run_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    v2 = load_v2()
    fig1_kwh_examples(v2, run, out)
    share = fig2_scaling(v2, out)
    aucs = fig3_roc(run, out)
    cm, f1 = fig4_confusion(run, out)
    print(f"\nchecks: squashed share {share:.3f}; AUCs {aucs}; confusion {cm.tolist()}; F1 {f1:.3f}")


if __name__ == "__main__":
    main()
