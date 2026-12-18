"""Download TRAINING images from the public "Kazakh Banknote Image Dataset" (Mendeley Data, CC BY 4.0).

Source: https://data.mendeley.com/datasets/gyw87k93yb/1  (version 1, published 2025-08-26)
Only single-denomination folders are used; the "Mix" folder (several denominations in one photo) is skipped,
because one photo must have one label. Images are resized to max 1024 px and saved as
data/train_pool/<class>/mendeley_<folder>_<file>.jpg, every file listed in data/train_pool/mendeley_sources.csv.

    python scripts/download_mendeley.py
"""
import csv
import io
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import TRAIN_POOL  # noqa: E402

DATASET = "gyw87k93yb"
API = f"https://data.mendeley.com/public-api/datasets/{DATASET}"
H = {"Accept": "application/json", "User-Agent": "csci1409-course-project/1.0 (educational)"}
# Mendeley folder name -> our class
FOLDER_TO_CLASS = {"500": "500", "1000": "1000", "2000": "2000", "5000_new": "5000", "5000_new_single": "5000",
                   "5000_old": "5000", "10000": "10000", "20000": "20000"}
OUT_CSV = TRAIN_POOL / "mendeley_sources.csv"


def fetch(job):
    f, folder, label = job
    out = TRAIN_POOL / label / f"mendeley_{folder}_{Path(f['filename']).stem}.jpg"
    if out.exists():
        return out, f, folder, label
    for k in range(4):
        try:
            r = requests.get(f["content_details"]["download_url"], headers=H, timeout=120)
            r.raise_for_status()
            img = ImageOps.exif_transpose(Image.open(io.BytesIO(r.content))).convert("RGB")
            img.thumbnail((1024, 1024))
            img.save(out, "JPEG", quality=90)
            return out, f, folder, label
        except Exception as e:
            time.sleep(5 * (k + 1))
            err = e
    print("failed", f["filename"], folder, err)
    return None


def main():
    meta = requests.get(API, headers=H, timeout=60).json()
    folders = {x["id"]: x["name"] for x in requests.get(f"{API}/folders/{meta['version']}", headers=H, timeout=60).json()}
    jobs = [(f, folders.get(f["folder_id"]), FOLDER_TO_CLASS[folders.get(f["folder_id"])])
            for f in meta["files"] if folders.get(f["folder_id"]) in FOLDER_TO_CLASS]
    print(f"{len(jobs)} images to download (license: {meta['data_licence']['short_name']})")
    with ThreadPoolExecutor(6) as ex, open(OUT_CSV, "w", newline="") as fcsv:
        w = csv.writer(fcsv)
        w.writerow(["file", "label", "mendeley_folder", "mendeley_filename", "sha256_original", "source", "license"])
        for i, res in enumerate(ex.map(fetch, jobs), 1):
            if res:
                out, f, folder, label = res
                w.writerow([str(out.relative_to(TRAIN_POOL.parent.parent)), label, folder, f["filename"],
                            f["content_details"]["sha256_hash"], f"https://data.mendeley.com/datasets/{DATASET}/1",
                            "CC BY 4.0"])
            if i % 100 == 0:
                print(i, "done")


if __name__ == "__main__":
    main()
