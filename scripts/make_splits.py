"""Make data/splits/{train,val,test}.csv.

train/val: from data/train_pool, split by GROUP so all photos of one physical banknote
(or one web image) land in the same split. Stratified by class. ~80/20.
test: everything in data/test (own phone photos).

    python scripts/make_splits.py
"""
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import CLASSES, IMAGE_EXTS, ROOT, SPLITS, TEST_DIR, TRAIN_POOL  # noqa: E402

SPLIT_SEED = 42


def scan(folder: Path) -> pd.DataFrame:
    rows = []
    for c in CLASSES:
        for f in sorted((folder / c).glob("*")):
            if f.suffix.lower() not in IMAGE_EXTS:
                continue
            stem = f.stem
            if stem.startswith("web_"):
                group, source = stem, "web"           # each web image is its own group
            elif stem.startswith("mendeley_"):
                group, source = stem, "mendeley"      # public dataset image, its own group
            else:
                parts = stem.split("_")                # <class>_<object>_<k>
                group, source = f"{c}_{parts[1]}", "own"
            rows.append(dict(path=str(f.relative_to(ROOT)), label=c, group=group, source=source))
    return pd.DataFrame(rows, columns=["path", "label", "group", "source"])


def main():
    SPLITS.mkdir(parents=True, exist_ok=True)
    pool, test = scan(TRAIN_POOL), scan(TEST_DIR)
    if pool.empty:
        sys.exit("data/train_pool is empty")

    shared = set(pool.group) & set(test.group)
    if shared:
        sys.exit(f"LEAKAGE: the same physical banknote is in train_pool and test: {sorted(shared)}")

    sgkf = StratifiedGroupKFold(n_splits=round(1 / 0.2), shuffle=True, random_state=SPLIT_SEED)
    train_idx, val_idx = next(sgkf.split(pool, pool.label, pool.group))
    train, val = pool.iloc[train_idx], pool.iloc[val_idx]
    assert not set(train.group) & set(val.group)

    train.to_csv(SPLITS / "train.csv", index=False)
    val.to_csv(SPLITS / "val.csv", index=False)
    test.to_csv(SPLITS / "test.csv", index=False)

    table = pd.DataFrame({
        "train": train.label.value_counts(), "val": val.label.value_counts(), "test": test.label.value_counts(),
    }).reindex(CLASSES).fillna(0).astype(int)
    table.loc["total"] = table.sum()
    print(table.to_string())
    print("\ntrain sources:", train.source.value_counts().to_dict(), "| val sources:", val.source.value_counts().to_dict())
    table.to_csv(SPLITS / "split_counts.csv")


if __name__ == "__main__":
    main()
