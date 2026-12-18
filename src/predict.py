"""Inference on any new photo.

    python -m src.predict --weights weights/finetune_best.pt photo.jpg
"""
import argparse

import torch

from .data import build_transforms, load_image
from .models import build_model
from .utils import get_device


def load(weights, device):
    ckpt = torch.load(weights, map_location=device)
    cfg = ckpt["config"]
    m = build_model(cfg["model"], len(cfg["classes"]), cfg["dropout"])
    m.load_state_dict(ckpt["state_dict"])
    return m.to(device).eval(), cfg["classes"]


@torch.no_grad()
def predict(model, classes, image_path, device, top=3):
    x = build_transforms(train=False, augment=False)(load_image(image_path)).unsqueeze(0).to(device)
    probs = torch.softmax(model(x), dim=1)[0].cpu()
    best = probs.argsort(descending=True)[:top]
    return [(classes[i], float(probs[i])) for i in best]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("images", nargs="+")
    a = ap.parse_args()
    device = get_device()
    model, classes = load(a.weights, device)
    for path in a.images:
        res = predict(model, classes, path, device)
        print(path, "->", ", ".join(f"{c}: {p:.3f}" for c, p in res))


if __name__ == "__main__":
    main()
