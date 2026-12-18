"""Copy phone photos into the dataset with the naming convention, shrink them, KEEP EXIF.

Put the original photos like this (object = one physical banknote):
    raw/test/5000/t01/IMG_1234.jpg ...      -> data/test/5000/5000_t01_01.jpg
    raw/train/5000/o01/IMG_2001.jpg ...     -> data/train_pool/5000/5000_o01_01.jpg

    python scripts/prepare_photos.py raw/test  data/test
    python scripts/prepare_photos.py raw/train data/train_pool

Object ids: test banknotes start with 't', own training banknotes with 'o'.
One physical banknote never appears in both (checked by make_splits.py).
"""
import sys
from pathlib import Path

from PIL import Image, ImageOps

try:
    import pillow_heif  # iPhone HEIC photos
    pillow_heif.register_heif_opener()
except ImportError:
    pass

MAX_SIDE = 1024
EXTS = {".jpg", ".jpeg", ".png", ".heic", ".heif"}


def main(src, dst):
    src, dst = Path(src), Path(dst)
    n = 0
    for class_dir in sorted(p for p in src.iterdir() if p.is_dir()):
        for obj_dir in sorted(p for p in class_dir.iterdir() if p.is_dir()):
            files = sorted(f for f in obj_dir.iterdir() if f.suffix.lower() in EXTS)
            for k, f in enumerate(files, 1):
                img = Image.open(f)
                exif = img.getexif()                 # date, camera model: proof that we took the photo
                img = ImageOps.exif_transpose(img).convert("RGB")
                exif[0x0112] = 1                     # orientation already applied
                img.thumbnail((MAX_SIDE, MAX_SIDE))
                out = dst / class_dir.name / f"{class_dir.name}_{obj_dir.name}_{k:02d}.jpg"
                out.parent.mkdir(parents=True, exist_ok=True)
                img.save(out, "JPEG", quality=90, exif=exif.tobytes())
                n += 1
    print(f"{n} photos -> {dst}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
