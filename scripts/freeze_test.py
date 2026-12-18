"""Record a SHA-256 checksum + EXIF of every test photo, or verify nothing changed since.

    python scripts/freeze_test.py           # write data/test/TEST_MANIFEST.csv (commit it with the photos)
    python scripts/freeze_test.py --verify  # fails if any test photo was added, removed or changed
"""
import hashlib
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import IMAGE_EXTS, ROOT, TEST_DIR  # noqa: E402

MANIFEST = TEST_DIR / "TEST_MANIFEST.csv"


def current():
    rows = []
    for f in sorted(TEST_DIR.rglob("*")):
        if f.suffix.lower() not in IMAGE_EXTS:
            continue
        exif = Image.open(f).getexif()
        rows.append(dict(path=str(f.relative_to(ROOT)), label=f.parent.name,
                         sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                         exif_datetime=exif.get(306, ""), camera=f"{exif.get(271, '')} {exif.get(272, '')}".strip()))
    return pd.DataFrame(rows)


def main():
    now = current()
    if "--verify" in sys.argv:
        old = pd.read_csv(MANIFEST, dtype=str).fillna("")
        if sorted(zip(old.path, old.sha256)) != sorted(zip(now.path, now.sha256)):
            sys.exit("TEST SET CHANGED since it was frozen")
        print(f"test set OK: {len(now)} photos unchanged")
        return
    now.to_csv(MANIFEST, index=False)
    print(f"{len(now)} test photos frozen -> {MANIFEST}")
    print(now.label.value_counts().to_string())
    print("photos without EXIF date:", int((now.exif_datetime == "").sum()))


if __name__ == "__main__":
    main()
