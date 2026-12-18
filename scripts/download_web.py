"""Download TRAINING images (never test) from Wikimedia Commons and Openverse, with source + license.

Every file goes to data/train_pool/<class>/web_<site>_<id>.jpg and gets a row in
data/train_pool/web_sources.csv. Look through the images afterwards and delete wrong ones
(other denomination, coins, collages) - see README "Labeling rules".

    python scripts/download_web.py --per-query 40
"""
import argparse
import csv
import hashlib
import io
import sys
import time
from pathlib import Path

import requests
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import TRAIN_POOL  # noqa: E402

UA = {"User-Agent": "csci1409-course-project/1.0 (educational image classification)"}
QUERIES = {
    "500": ["500 tenge banknote", "500 тенге купюра"],
    "1000": ["1000 tenge banknote", "1000 тенге купюра"],
    "2000": ["2000 tenge banknote", "2000 тенге купюра"],
    "5000": ["5000 tenge banknote", "5000 тенге купюра"],
    "10000": ["10000 tenge banknote", "10000 тенге купюра"],
    "20000": ["20000 tenge banknote", "20000 тенге купюра"],
}
SOURCES_CSV = TRAIN_POOL / "web_sources.csv"
def get_json(url, params, tries=6):
    """GET with polite retries: the APIs answer 429 when we ask too fast."""
    for k in range(tries):
        r = requests.get(url, headers=UA, timeout=30, params=params)
        if r.status_code == 429:
            time.sleep(30 * (k + 1))
            continue
        r.raise_for_status()
        time.sleep(1.0)
        return r.json()
    raise RuntimeError(f"rate limited: {url}")


FIELDS = ["file", "label", "site", "page_url", "image_url", "license", "creator", "title", "query"]


def commons(query, n):
    r = get_json("https://commons.wikimedia.org/w/api.php", dict(
        action="query", format="json", generator="search", gsrsearch=query, gsrnamespace=6, gsrlimit=n,
        prop="imageinfo", iiprop="url|extmetadata|mime", iiurlwidth=800))
    for p in r.get("query", {}).get("pages", {}).values():
        ii = p.get("imageinfo", [{}])[0]
        if not ii.get("mime", "").startswith("image/") or ii.get("mime") == "image/svg+xml":
            continue
        meta = ii.get("extmetadata", {})
        yield dict(site="commons", id=str(p["pageid"]), image_url=ii.get("thumburl") or ii["url"],
                   page_url=ii.get("descriptionurl", ""), license=meta.get("LicenseShortName", {}).get("value", ""),
                   creator=meta.get("Artist", {}).get("value", "")[:200], title=p.get("title", ""))


def commons_category(cat, n, depth=2):
    """All image files of a Commons category and its subcategories (e.g. 'Kazakhstan tenge banknotes 5000')."""
    api = "https://commons.wikimedia.org/w/api.php"
    cats, seen_cats = [f"Category:{cat}"], set()
    for _ in range(depth + 1):
        nxt = []
        for c in cats:
            if c in seen_cats:
                continue
            seen_cats.add(c)
            r = get_json(api, dict(
                action="query", format="json", generator="categorymembers", gcmtitle=c, gcmtype="file",
                gcmlimit=n, prop="imageinfo", iiprop="url|extmetadata|mime", iiurlwidth=800))
            for p in r.get("query", {}).get("pages", {}).values():
                ii = p.get("imageinfo", [{}])[0]
                if not ii.get("mime", "").startswith("image/") or ii.get("mime") == "image/svg+xml":
                    continue
                meta = ii.get("extmetadata", {})
                yield dict(site="commons", id=str(p["pageid"]), image_url=ii.get("thumburl") or ii["url"],
                           page_url=ii.get("descriptionurl", ""),
                           license=meta.get("LicenseShortName", {}).get("value", ""),
                           creator=meta.get("Artist", {}).get("value", "")[:200], title=p.get("title", ""))
            sub = get_json(api, dict(
                action="query", format="json", list="categorymembers", cmtitle=c, cmtype="subcat", cmlimit=100))
            nxt += [m["title"] for m in sub.get("query", {}).get("categorymembers", [])]
        cats = nxt


def openverse(query, n):
    r = get_json("https://api.openverse.org/v1/images/", dict(q=query, page_size=min(n, 20)))
    for it in r.get("results", []):
        yield dict(site="openverse", id=it["id"], image_url=it["url"], page_url=it.get("foreign_landing_url", ""),
                   license=f"{it.get('license', '')} {it.get('license_version', '')}".strip(),
                   creator=it.get("creator") or "", title=it.get("title") or "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-query", type=int, default=40)
    a = ap.parse_args()
    seen = set()
    if SOURCES_CSV.exists():
        seen = {row["image_url"] for row in csv.DictReader(open(SOURCES_CSV))}
    new = not SOURCES_CSV.exists()
    with open(SOURCES_CSV, "a", newline="") as fcsv:
        w = csv.DictWriter(fcsv, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for label, queries in QUERIES.items():
            got = 0
            jobs = [(commons_category, f"Kazakhstan tenge banknotes {label}")]
            jobs += [(s, q) for q in queries for s in (commons, openverse)]
            for search, q in jobs:
                try:
                    items = list(search(q, a.per_query))
                except Exception as e:
                    print("search failed", search.__name__, q, e); continue
                for it in items:
                    if it["image_url"] in seen:
                        continue
                    seen.add(it["image_url"])
                    try:
                        resp = requests.get(it["image_url"], headers=UA, timeout=30)
                        if resp.status_code == 429:
                            time.sleep(30); resp = requests.get(it["image_url"], headers=UA, timeout=30)
                        data = resp.content
                        img = Image.open(io.BytesIO(data)).convert("RGB")
                    except Exception:
                        continue
                    if min(img.size) < 120:
                        continue
                    img.thumbnail((1024, 1024))
                    short = hashlib.md5(it["image_url"].encode()).hexdigest()[:10]
                    out = TRAIN_POOL / label / f"web_{it['site']}_{short}.jpg"
                    img.save(out, "JPEG", quality=90)
                    w.writerow(dict(file=str(out.relative_to(TRAIN_POOL.parent.parent)), label=label,
                                    site=it["site"], page_url=it["page_url"], image_url=it["image_url"],
                                    license=it["license"], creator=it["creator"], title=it["title"], query=q))
                    got += 1
                    time.sleep(1.0)
            print(f"{label}: {got} images")


if __name__ == "__main__":
    main()
