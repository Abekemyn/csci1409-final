"""Pilot (dry-run) split: hold out 25 public Mendeley images per class as a PILOT test.

This is NOT the course test set (that must be own phone photos, frozen before training).
It only checks that the full pipeline works and gives a first idea of the numbers.
Caveat: the Mendeley dataset may contain several photos of the same physical banknote,
so pilot-test scores can be optimistic (possible near-duplicate leakage).

    python scripts/make_pilot_split.py
    PILOT=1 python -m src.train --model finetune --seed 0
"""
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
src, dst = ROOT / "data/splits", ROOT / "data/splits_pilot"
dst.mkdir(parents=True, exist_ok=True)
train = pd.read_csv(src / "train.csv", dtype={"label": str})
val = pd.read_csv(src / "val.csv", dtype={"label": str})
pool = train[train.source == "mendeley"]
test = pool.groupby("label", group_keys=False).sample(n=25, random_state=42)
train = train.drop(test.index)
train.to_csv(dst / "train.csv", index=False)
val.to_csv(dst / "val.csv", index=False)
test.to_csv(dst / "test.csv", index=False)
print(pd.DataFrame({"train": train.label.value_counts(), "val": val.label.value_counts(),
                    "pilot_test": test.label.value_counts()}).loc[[c for c in
      ["500","1000","2000","5000","10000","20000"]]].to_string())
