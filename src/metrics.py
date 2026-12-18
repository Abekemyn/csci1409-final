"""Recompute every metric from a saved predictions CSV, without running any model.

    python -m src.metrics runs/finetune_aug_d0.0_s0/test_predictions.csv
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from .config import CLASSES


def compute(pred_csv):
    df = pd.read_csv(pred_csv, dtype={"true": str, "pred": str})
    y_true, y_pred = df["true"], df["pred"]
    acc = accuracy_score(y_true, y_pred)
    # macro-F1: F1 of every class separately, then the plain average -> every class counts equally
    macro_f1 = f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)   # rows = true class, columns = predicted
    report = classification_report(y_true, y_pred, labels=CLASSES, digits=3, zero_division=0)
    return dict(n=len(df), accuracy=acc, macro_f1=macro_f1, cm=cm, report=report)


def plot_cm(cm, path, title):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45)
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("pred_csv")
    p.add_argument("--plot", action="store_true", help="also save confusion_matrix.png next to the CSV")
    a = p.parse_args()
    m = compute(a.pred_csv)
    print(f"n = {m['n']}\naccuracy = {m['accuracy']:.4f}\nmacro-F1 = {m['macro_f1']:.4f}\n")
    print("confusion matrix (rows = true, columns = predicted):", CLASSES)
    print(m["cm"])
    print("\n" + m["report"])
    if a.plot:
        out = Path(a.pred_csv).with_name(Path(a.pred_csv).stem.replace("predictions", "confusion_matrix") + ".png")
        plot_cm(m["cm"], out, Path(a.pred_csv).parent.name)
        print("saved", out)


if __name__ == "__main__":
    main()
