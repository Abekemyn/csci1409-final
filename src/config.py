"""Project-wide settings. Change CLASSES here to switch the task."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
TRAIN_POOL = DATA / "train_pool"   # web images + own training photos (train/val come from here)
TEST_DIR = DATA / "test"           # own phone photos, frozen before training
SPLITS = DATA / "splits"
RUNS = ROOT / "runs"
RESULTS = ROOT / "results"
EXPERIMENT_LOG = ROOT / "experiments.csv"

# Kazakhstani banknotes, one folder per class (folder name == class name)
CLASSES = ["500", "1000", "2000", "5000", "10000", "20000"]

IMG_SIZE = 224
# ImageNet statistics: the pretrained ResNet18 expects inputs normalised this way.
# We use the same normalisation for the scratch CNN so the only differences are model + pretraining.
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

VAL_FRACTION = 0.2
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".heic"}
