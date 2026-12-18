"""Train one model on train.csv, choose the best epoch on val.csv. The test set is NOT touched here.

Example:
    python -m src.train --model finetune --seed 0
    python -m src.train --model scratch --seed 0 --no-aug
"""
import argparse
import csv
import sys
import time
import traceback
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score

from .config import CLASSES, EXPERIMENT_LOG, RUNS
from .data import make_loader
from .models import build_model, count_params
from .utils import env_info, get_device, save_json, set_seed

DEFAULT_LR = {"scratch": 1e-3, "finetune": 1e-4, "frozen": 1e-3}
LOG_FIELDS = ["run_id", "time", "model", "augment", "dropout", "seed", "epochs", "lr", "batch_size",
              "best_epoch", "val_loss", "val_acc", "val_macro_f1", "train_minutes", "status", "notes", "command"]


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["scratch", "finetune", "frozen"], required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=None, help="default depends on the model")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=None, help="default 0.3 for scratch, 0.0 for ResNet")
    p.add_argument("--no-aug", action="store_true", help="turn data augmentation off")
    p.add_argument("--tag", default="", help="extra text for the run name")
    p.add_argument("--notes", default="")
    p.add_argument("--workers", type=int, default=2)
    return p.parse_args(argv)


def run_one_epoch(model, loader, loss_fn, device, optimizer=None):
    """One pass over a loader. With an optimizer: train step; without: evaluation only."""
    training = optimizer is not None
    model.train(training)
    total_loss, y_true, y_pred = 0.0, [], []
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = loss_fn(logits, y)          # cross-entropy = -log softmax(logits)[true class]
            if training:
                optimizer.zero_grad()
                loss.backward()                # backpropagation: gradients of loss w.r.t. weights
                optimizer.step()               # AdamW update
            total_loss += loss.item() * x.size(0)
            y_true += y.tolist()
            y_pred += logits.argmax(1).tolist()
    n = len(loader.dataset)
    return total_loss / n, accuracy_score(y_true, y_pred), f1_score(y_true, y_pred, average="macro")


def plot_curves(hist: pd.DataFrame, path, title):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(hist.epoch, hist.train_loss, label="train")
    ax[0].plot(hist.epoch, hist.val_loss, label="val")
    ax[0].set_title("Cross-entropy loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(hist.epoch, hist.val_macro_f1, label="val macro-F1")
    ax[1].plot(hist.epoch, hist.val_acc, label="val accuracy")
    ax[1].set_title("Validation metrics"); ax[1].set_xlabel("epoch"); ax[1].legend()
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def log_experiment(row: dict):
    new = not EXPERIMENT_LOG.exists()
    with open(EXPERIMENT_LOG, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in LOG_FIELDS})


def main(argv=None):
    args = parse_args(argv)
    augment = not args.no_aug
    lr = args.lr if args.lr is not None else DEFAULT_LR[args.model]
    dropout = args.dropout if args.dropout is not None else (0.3 if args.model == "scratch" else 0.0)
    run_id = f"{args.model}_{'aug' if augment else 'noaug'}_d{dropout}_s{args.seed}" + (f"_{args.tag}" if args.tag else "")
    out = RUNS / run_id
    out.mkdir(parents=True, exist_ok=True)
    command = "python -m src.train " + " ".join(sys.argv[1:] if argv is None else argv)
    row = dict(run_id=run_id, time=datetime.now().isoformat(timespec="seconds"), model=args.model,
               augment=augment, dropout=dropout, seed=args.seed, epochs=args.epochs, lr=lr,
               batch_size=args.batch_size, notes=args.notes, command=command, status="failed")
    t0 = time.time()
    try:
        set_seed(args.seed)
        device = get_device()
        train_dl = make_loader("train", True, augment, args.batch_size, args.seed, args.workers)
        val_dl = make_loader("val", False, False, args.batch_size, args.seed, args.workers)

        model = build_model(args.model, len(CLASSES), dropout).to(device)
        total, trainable = count_params(model)
        print(f"{run_id}: {total:,} params, {trainable:,} trainable, device={device}, "
              f"train={len(train_dl.dataset)} val={len(val_dl.dataset)}")

        loss_fn = nn.CrossEntropyLoss()
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

        config = dict(vars(args), lr=lr, dropout=dropout, augment=augment, run_id=run_id,
                      classes=CLASSES, params_total=total, params_trainable=trainable)
        save_json(config, out / "config.json")
        save_json(env_info(), out / "env.json")

        history, best = [], None
        for epoch in range(1, args.epochs + 1):
            tr_loss, tr_acc, tr_f1 = run_one_epoch(model, train_dl, loss_fn, device, optimizer)
            va_loss, va_acc, va_f1 = run_one_epoch(model, val_dl, loss_fn, device)
            scheduler.step()
            history.append(dict(epoch=epoch, train_loss=tr_loss, train_acc=tr_acc, train_macro_f1=tr_f1,
                                val_loss=va_loss, val_acc=va_acc, val_macro_f1=va_f1))
            print(f"epoch {epoch:2d} | train loss {tr_loss:.3f} acc {tr_acc:.3f} | "
                  f"val loss {va_loss:.3f} acc {va_acc:.3f} macro-F1 {va_f1:.3f}")
            # model selection on VALIDATION macro-F1 (ties broken by lower val loss)
            if best is None or (va_f1, -va_loss) > (best["val_macro_f1"], -best["val_loss"]):
                best = history[-1]
                torch.save({"state_dict": model.state_dict(), "config": config, "epoch": epoch}, out / "best.pt")

        hist = pd.DataFrame(history)
        hist.to_csv(out / "history.csv", index=False)
        plot_curves(hist, out / "curves.png", run_id)
        row.update(best_epoch=best["epoch"], val_loss=round(best["val_loss"], 4), val_acc=round(best["val_acc"], 4),
                   val_macro_f1=round(best["val_macro_f1"], 4), status="ok")
        print(f"best epoch {best['epoch']}: val macro-F1 {best['val_macro_f1']:.4f} -> {out/'best.pt'}")
    except Exception:
        traceback.print_exc()
        row["notes"] = (row["notes"] + " | " + traceback.format_exc().strip().splitlines()[-1]).strip(" |")
        raise
    finally:
        row["train_minutes"] = round((time.time() - t0) / 60, 2)
        log_experiment(row)   # failed runs are logged too


if __name__ == "__main__":
    main()
