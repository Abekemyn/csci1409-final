"""Run a trained model on a split and SAVE its predictions; metrics are then computed from that file.

    python -m src.evaluate --run runs/finetune_aug_d0.0_s0 --split val
    python -m src.evaluate --run runs/finetune_aug_d0.0_s0 --split test   # only once, at the very end
"""
import argparse
import csv
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch

from .config import CLASSES, RESULTS, ROOT, SPLITS
from .data import build_transforms, load_image
from .metrics import compute, plot_cm
from .models import build_model
from .utils import get_device


def load_trained(run_dir, device):
    ckpt = torch.load(Path(run_dir) / "best.pt", map_location=device)
    cfg = ckpt["config"]
    model = build_model(cfg["model"], len(cfg["classes"]), cfg["dropout"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), cfg


@torch.no_grad()
def predict_paths(model, paths, device, batch_size=32):
    tf = build_transforms(train=False, augment=False)
    probs = []
    for i in range(0, len(paths), batch_size):
        x = torch.stack([tf(load_image(ROOT / p)) for p in paths[i:i + batch_size]]).to(device)
        probs.append(torch.softmax(model(x), dim=1).cpu())
    return torch.cat(probs).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", choices=["val", "test"], required=True)
    a = ap.parse_args()
    device = get_device()
    model, cfg = load_trained(a.run, device)
    df = pd.read_csv(SPLITS / f"{a.split}.csv", dtype={"label": str})
    probs = predict_paths(model, df["path"].tolist(), device)

    out = pd.DataFrame({"path": df["path"], "true": df["label"],
                        "pred": [CLASSES[i] for i in probs.argmax(1)], "confidence": probs.max(1).round(4)})
    for j, c in enumerate(CLASSES):
        out[f"p_{c}"] = probs[:, j].round(4)
    pred_csv = Path(a.run) / f"{a.split}_predictions.csv"
    out.to_csv(pred_csv, index=False)

    m = compute(pred_csv)
    plot_cm(m["cm"], Path(a.run) / f"{a.split}_confusion_matrix.png", f"{cfg['run_id']} ({a.split})")
    print(f"{cfg['run_id']} on {a.split}: n={m['n']} accuracy={m['accuracy']:.4f} macro-F1={m['macro_f1']:.4f}")
    print(m["report"])

    if a.split == "test":   # audit trail: when each model saw the test set
        RESULTS.mkdir(exist_ok=True)
        log = RESULTS / "test_evaluations.csv"
        new = not log.exists()
        with open(log, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["time", "run_id", "n", "accuracy", "macro_f1"])
            w.writerow([datetime.now().isoformat(timespec="seconds"), cfg["run_id"], m["n"],
                        round(m["accuracy"], 4), round(m["macro_f1"], 4)])


if __name__ == "__main__":
    main()
