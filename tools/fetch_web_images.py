"""Download openly licensed photos of people wearing glasses, to label with tools/label_images.py.

  python tools/fetch_web_images.py                  # ~300 photos from Openverse (Creative Commons / public domain)
  python tools/fetch_web_images.py --limit 100 --source commons   # from Wikimedia Commons instead
  python tools/fetch_web_images.py --query "teacher wearing glasses" --query "glasses presentation"

Only uses open image libraries with clear licences (Openverse, Wikimedia Commons), never random websites.
Photos are shrunk to 800 px and saved in data/web_images/, with data/web_images/manifest.csv recording
where each came from, who made it and its licence. That's enough for a non-commercial school project; if you
show any photo in a report, credit it from the manifest. Once labelled, label_images.py --clean can delete
the photos and keep only the numbers the model needs.
"""
import argparse
import csv
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

UA = "oral-coach-gaze-dataset/0.1 (non-commercial student project)"
QUERIES = ["person wearing glasses portrait", "man with glasses portrait", "woman with glasses portrait",
           "eyeglasses portrait", "student wearing glasses", "speaker wearing glasses",
           "person with glasses looking away", "person with glasses looking at camera",
           "glasses headshot", "presenter with glasses", "glasses reading", "spectacles face"]
OPEN_LICENSES = "cc0,pdm,by,by-sa,by-nc,by-nc-sa,by-nd,by-nc-nd"
MANIFEST = ["file", "source", "id", "title", "creator", "license", "license_url", "landing_url", "query"]


def get(url: str, timeout=30) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def openverse(query: str, page: int):
    """Yields dicts with id, image url, credit fields."""
    qs = urllib.parse.urlencode({"q": query, "page": page, "page_size": 20, "license": OPEN_LICENSES,
                                 "mature": "false"})
    data = json.loads(get(f"https://api.openverse.org/v1/images/?{qs}"))
    for r in data.get("results", []):
        if r.get("filetype") not in (None, "jpg", "jpeg", "png", "webp"):
            continue
        yield {"source": "openverse", "id": r["id"], "url": r.get("thumbnail") or r["url"], "full": r["url"],
               "title": r.get("title") or "", "creator": r.get("creator") or "",
               "license": f"{r.get('license', '')} {r.get('license_version', '')}".strip(),
               "license_url": r.get("license_url") or "", "landing_url": r.get("foreign_landing_url") or ""}


def commons(query: str, page: int):
    qs = urllib.parse.urlencode({"action": "query", "format": "json", "generator": "search",
                                 "gsrnamespace": 6, "gsrsearch": f"{query} filetype:bitmap", "gsrlimit": 20,
                                 "gsroffset": (page - 1) * 20, "prop": "imageinfo",
                                 "iiprop": "url|extmetadata|mime", "iiurlwidth": 800})
    data = json.loads(get(f"https://commons.wikimedia.org/w/api.php?{qs}"))
    for p in (data.get("query", {}).get("pages", {}) or {}).values():
        info = (p.get("imageinfo") or [{}])[0]
        if info.get("mime") not in ("image/jpeg", "image/png", "image/webp"):
            continue
        meta = info.get("extmetadata", {})

        def m(k):
            return re.sub(r"<[^>]+>", "", meta.get(k, {}).get("value", "")).strip()
        yield {"source": "commons", "id": str(p["pageid"]), "url": info.get("thumburl") or info["url"],
               "full": info["url"], "title": p.get("title", ""), "creator": m("Artist"),
               "license": m("LicenseShortName"), "license_url": m("LicenseUrl"),
               "landing_url": info.get("descriptionurl", "")}


def save_small(raw: bytes, path: str, max_side=800) -> bool:
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None or min(img.shape[:2]) < 120:
        return False
    s = max_side / max(img.shape[:2])
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, 90])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["openverse", "commons"], default="openverse")
    ap.add_argument("--query", action="append", help="search words (repeatable); default: a built-in list")
    ap.add_argument("--limit", type=int, default=300, help="stop after this many new photos")
    ap.add_argument("--pages", type=int, default=5, help="result pages per query (20 photos each)")
    ap.add_argument("--out", default="data/web_images")
    args = ap.parse_args()
    os.chdir(ROOT)
    os.makedirs(args.out, exist_ok=True)

    man_path = os.path.join(args.out, "manifest.csv")
    seen = set()
    if os.path.exists(man_path):
        with open(man_path, encoding="utf-8") as f:
            seen = {(r["source"], r["id"]) for r in csv.DictReader(f)}
    new_file = not os.path.exists(man_path)
    man = open(man_path, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(man, MANIFEST, extrasaction="ignore")
    if new_file:
        w.writeheader()

    search = openverse if args.source == "openverse" else commons
    got = 0
    for q in args.query or QUERIES:
        for page in range(1, args.pages + 1):
            if got >= args.limit:
                break
            try:
                items = list(search(q, page))
            except Exception as e:
                print(f"  search '{q}' page {page} failed: {e}", file=sys.stderr)
                break
            if not items:
                break
            for it in items:
                if got >= args.limit or (it["source"], it["id"]) in seen:
                    continue
                seen.add((it["source"], it["id"]))
                fname = f"{it['source']}-{it['id']}.jpg"
                try:
                    raw = get(it["url"])
                except Exception:
                    try:
                        raw = get(it["full"])
                    except Exception as e:
                        print(f"  skip {fname}: {e}", file=sys.stderr)
                        continue
                if not save_small(raw, os.path.join(args.out, fname)):
                    continue
                w.writerow({**it, "file": fname, "query": q})
                man.flush()
                got += 1
                time.sleep(0.5)  # be polite to free services
            print(f"'{q}' page {page}: {got} photos so far")
            time.sleep(1.0)
    man.close()
    print(f"done: {got} new photos in {args.out}. Next: python tools/label_images.py")


if __name__ == "__main__":
    main()
