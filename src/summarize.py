"""Mean and standard deviation over seeds, from the saved prediction files only.

    python -m src.summarize            # test results (after the final evaluation)
    python -m src.summarize --split val
"""
import argparse
import json

import pandas as pd

from .config import RESULTS, RUNS
from .metrics import compute


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["val", "test"])
    a = ap.parse_args()
    rows = []
    for pred in sorted(RUNS.glob(f"*/{a.split}_predictions.csv")):
        cfg = json.load(open(pred.parent / "config.json"))
        m = compute(pred)
        rows.append(dict(run_id=cfg["run_id"], model=cfg["model"], augment=cfg["augment"], dropout=cfg["dropout"],
                         seed=cfg["seed"], accuracy=m["accuracy"], macro_f1=m["macro_f1"]))
    if not rows:
        print("no prediction files found"); return
    per_run = pd.DataFrame(rows)
    # std with ddof=1 (sample standard deviation over the 3 seeds)
    summary = (per_run.groupby(["model", "augment", "dropout"])
               .agg(n_seeds=("seed", "count"), macro_f1_mean=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"),
                    acc_mean=("accuracy", "mean"), acc_std=("accuracy", "std"))
               .round(4).reset_index())
    RESULTS.mkdir(exist_ok=True)
    per_run.round(4).to_csv(RESULTS / f"{a.split}_per_run.csv", index=False)
    summary.to_csv(RESULTS / f"{a.split}_summary.csv", index=False)
    print(per_run.round(4).to_string(index=False), "\n")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
