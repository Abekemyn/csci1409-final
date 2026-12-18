"""Find exact and near-duplicate images with a perceptual hash (pHash).

Near-duplicate = Hamming distance between 64-bit pHashes <= THRESHOLD.
 - inside train_pool: reported (use --move to move the extra copies to data/removed_duplicates/)
 - between train_pool and test: this is leakage, the script exits with an error

    python scripts/check_duplicates.py [--move]
"""
import shutil
import sys
from itertools import combinations
from pathlib import Path

import imagehash
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import DATA, IMAGE_EXTS, RESULTS, ROOT, TEST_DIR, TRAIN_POOL  # noqa: E402

THRESHOLD = 6


def hashes(folder):
    out = {}
    for f in sorted(folder.rglob("*")):
        if f.suffix.lower() in IMAGE_EXTS:
            out[f] = imagehash.phash(Image.open(f).convert("RGB"))
    return out


def main():
    move = "--move" in sys.argv
    pool, test = hashes(TRAIN_POOL), hashes(TEST_DIR)
    rows = []
    for (a, ha), (b, hb) in combinations(pool.items(), 2):
        d = ha - hb
        if d <= THRESHOLD:
            rows.append(dict(kind="pool-pool", a=a.relative_to(ROOT), b=b.relative_to(ROOT), distance=d))
    for (a, ha), (b, hb) in combinations(test.items(), 2):
        d = ha - hb
        if d == 0:
            rows.append(dict(kind="test-test exact", a=a.relative_to(ROOT), b=b.relative_to(ROOT), distance=d))
    cross = []
    for a, ha in pool.items():
        for b, hb in test.items():
            d = ha - hb
            if d <= THRESHOLD:
                cross.append(dict(kind="POOL-TEST LEAK", a=a.relative_to(ROOT), b=b.relative_to(ROOT), distance=d))
    df = pd.DataFrame(rows + cross, columns=["kind", "a", "b", "distance"])
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / "duplicates.csv", index=False)
    print(f"{len(pool)} pool images, {len(test)} test images, {len(df)} suspicious pairs -> results/duplicates.csv")
    if len(df):
        print(df.to_string(index=False))

    if move:
        dst = DATA / "removed_duplicates"
        moved = set()
        for r in rows:
            if r["kind"] == "pool-pool" and ROOT / r["a"] not in moved and (ROOT / r["b"]).exists():
                target = dst / Path(r["b"]).relative_to("data/train_pool")
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(ROOT / r["b"], target)
                moved.add(ROOT / r["b"])
        print(f"moved {len(moved)} duplicates to {dst}")
    if cross:
        sys.exit("LEAKAGE between train_pool and test, fix it before training")


if __name__ == "__main__":
    main()
