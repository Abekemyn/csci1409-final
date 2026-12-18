"""Dataset and transforms. Splits are read from CSV files made by scripts/make_splits.py."""
import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .config import CLASSES, IMG_SIZE, MEAN, ROOT, SPLITS, STD

CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}


def load_image(path) -> Image.Image:
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)   # phone photos store rotation in EXIF
    return img.convert("RGB")


def build_transforms(train: bool, augment: bool):
    eval_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    if not (train and augment):
        return eval_tf
    # Augmentation imitates what changes on real phone photos: framing, angle, light.
    # No horizontal flip: a mirrored banknote never appears in reality.
    return transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.6, 1.0), ratio=(0.75, 1.33)),
        transforms.RandomRotation(15),
        transforms.RandomPerspective(distortion_scale=0.2, p=0.5),
        transforms.ColorJitter(brightness=0.4, contrast=0.3, saturation=0.3, hue=0.03),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


class ImageCSV(Dataset):
    """Rows of a split CSV: path (relative to repo root), label (class name)."""

    def __init__(self, csv_path, transform):
        self.df = pd.read_csv(csv_path)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = load_image(ROOT / row["path"])
        return self.transform(img), CLASS_TO_IDX[str(row["label"])]


def make_loader(split: str, train: bool, augment: bool, batch_size: int, seed: int, num_workers: int = 2):
    ds = ImageCSV(SPLITS / f"{split}.csv", build_transforms(train, augment))
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=train, num_workers=num_workers,
                      generator=g, pin_memory=torch.cuda.is_available())
