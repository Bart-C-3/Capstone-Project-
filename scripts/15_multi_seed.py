"""
Repeat the detector over several random seeds to get error bars
================================================================
For each seed this runs
  11_train_lstm_detector_v2.py --seed S   (default config: weekly CNN-LSTM, raw data, 50/50)
  14_gbm_ensemble.py           --seed S   (LightGBM + LSTM ensemble = the decision-maker)
A seed changes which honest customers are sampled for the 50/50 set, the
train/val/test split and the network's start weights, so the spread covers
data sampling as well as training noise.

Output: data/lstm-hybrid-v2/raw/multi_seed/
          seed_results.csv   one row per seed and model
          summary.json       mean and standard deviation per model and metric

Usage
    python 15_multi_seed.py                       seeds 42..46
    python 15_multi_seed.py --seeds 1 2 3 --no-push
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
OUT = SCRIPT_DIR / "data" / "lstm-hybrid-v2" / "raw" / "multi_seed"
METRICS = ["accuracy", "f1", "precision", "recall", "specificity", "auc", "mcc"]


def run(cmd):
    print("\n>>> " + " ".join(cmd), flush=True)
    if subprocess.call(cmd, cwd=SCRIPT_DIR) != 0:
        raise SystemExit("[ERROR] step failed")


def main():
    ap = argparse.ArgumentParser(description="Detector results over several seeds")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--no-push", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    py = sys.executable

    rows = []
    for seed in args.seeds:
        name = f"seed_{seed}"
        run([py, "11_train_lstm_detector_v2.py", "--seed", str(seed), "--run-name", name, "--no-push"]
            + (["--allow-cpu"] if args.allow_cpu else []))
        run_dir = SCRIPT_DIR / "data" / "lstm-hybrid-v2" / "raw" / name
        run([py, "14_gbm_ensemble.py", "--lstm-run", str(run_dir), "--seed", str(seed), "--no-push"])
        res = json.loads((run_dir / "ensemble" / "ensemble_results.json").read_text(encoding="utf-8"))
        for model in ("lstm", "lightgbm", "ensemble"):
            rows.append({"seed": seed, "model": model, **{m: res[model][m] for m in METRICS}})
        pd.DataFrame(rows).to_csv(OUT / "seed_results.csv", index=False)   # save as we go

    df = pd.DataFrame(rows)
    summary = {}
    print(f"\nTest results over {len(args.seeds)} seeds (mean ± standard deviation):")
    print(f"  {'model':<10}" + "".join(f"{m:>16}" for m in METRICS))
    for model in ("lstm", "lightgbm", "ensemble"):
        d = df[df.model == model]
        summary[model] = {m: {"mean": float(d[m].mean()), "std": float(d[m].std(ddof=1))} for m in METRICS}
        print(f"  {model:<10}" + "".join(f"{d[m].mean():>9.3f} ± {d[m].std(ddof=1):.3f}" for m in METRICS))
    summary["seeds"] = args.seeds
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved to {OUT}")

    if not args.no_push:
        try:
            from repo_sync import push_run
        except ImportError:
            print("[repo_sync] repo_sync.py not found, skipping GitHub upload.")
        else:
            e = summary["ensemble"]
            push_run(__file__, "lstm-hybrid-v2-multi-seed", [OUT / "seed_results.csv", OUT / "summary.json"],
                     message=f"Multi-seed: ensemble F1 {e['f1']['mean']:.3f} ± {e['f1']['std']:.3f}",
                     allow_weights=False)


if __name__ == "__main__":
    main()
