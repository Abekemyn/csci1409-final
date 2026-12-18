"""Error analysis.

Step 1 - collect errors and draw them:
    python -m src.errors --run runs/finetune_aug_d0.0_s0
  -> results/errors/<run>/errors.csv  (fill the 'cause' column by hand after looking at each photo)
  -> results/errors/<run>/errors_grid.png

Step 2 - after filling 'cause', count errors by cause:
    python -m src.errors --run runs/finetune_aug_d0.0_s0 --count
Allowed causes: light, angle, background, look-alike, label-error, other
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .config import RESULTS, ROOT
from .data import load_image

CAUSES = ["light", "angle", "background", "look-alike", "label-error", "other"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--count", action="store_true")
    a = ap.parse_args()
    run = Path(a.run).name
    out = RESULTS / "errors" / run
    out.mkdir(parents=True, exist_ok=True)
    err_csv = out / "errors.csv"

    if a.count:
        e = pd.read_csv(err_csv)
        bad = e[~e["cause"].isin(CAUSES)]
        if len(bad):
            print(f"{len(bad)} rows without a valid cause, fill them first:\n", bad[["path", "cause"]])
        print(e["cause"].value_counts().to_string())
        print("\nby true class -> predicted:")
        print(e.groupby(["true", "pred"]).size().sort_values(ascending=False).to_string())
        return

    df = pd.read_csv(Path(a.run) / f"{a.split}_predictions.csv", dtype={"true": str, "pred": str})
    e = df[df["true"] != df["pred"]].sort_values("confidence", ascending=False)
    if err_csv.exists():
        print(f"{err_csv} exists, not overwriting your filled causes"); return
    e = e[["path", "true", "pred", "confidence"]].assign(cause="", note="")
    e.to_csv(err_csv, index=False)
    print(f"{len(e)} errors out of {len(df)} -> {err_csv}")

    show = e.head(24)
    if len(show):
        cols = 6
        rows = (len(show) + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3.3), squeeze=False)
        for ax in axes.flat:
            ax.axis("off")
        for ax, (_, r) in zip(axes.flat, show.iterrows()):
            img = load_image(ROOT / r["path"]); img.thumbnail((400, 400))
            ax.imshow(img)
            ax.set_title(f"true {r['true']} -> {r['pred']}\nconf {r['confidence']:.2f}\n{Path(r['path']).name}", fontsize=8)
        fig.tight_layout(); fig.savefig(out / "errors_grid.png", dpi=110); plt.close(fig)
        print("grid ->", out / "errors_grid.png")


if __name__ == "__main__":
    main()
