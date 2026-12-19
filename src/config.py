"""Project-wide settings. Change CLASSES here to switch the task."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
TRAIN_POOL = DATA / "train_pool"   # web images + own training photos (train/val come from here)
TEST_DIR = DATA / "test"           # own phone photos, frozen before training
# PILOT=1 = dry run on a held-out part of the public data (NOT the real test set of own photos).
# Everything goes to separate *_pilot folders so it never mixes with the real experiments.
_PILOT = os.environ.get("PILOT") == "1"
_SFX = "_pilot" if _PILOT else ""
SPLITS = DATA / f"splits{_SFX}"
RUNS = ROOT / f"runs{_SFX}"
RESULTS = ROOT / f"results{_SFX}"
EXPERIMENT_LOG = ROOT / f"experiments{_SFX}.csv"

# Kazakhstani banknotes, one folder per class (folder name == class name)
CLASSES = ["500", "1000", "2000", "5000", "10000", "20000"]

IMG_SIZE = 224
# ImageNet statistics: the pretrained ResNet18 expects inputs normalised this way.
# We use the same normalisation for the scratch CNN so the only differences are model + pretraining.
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

VAL_FRACTION = 0.2
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".heic"}
