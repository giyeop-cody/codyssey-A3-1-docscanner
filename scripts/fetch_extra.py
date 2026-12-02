"""추가 테스트 이미지(공개 예제 레포 + DocUNet 벤치마크)를 내려받는다.

    python scripts/fetch_extra.py             # GitHub 예제 이미지 (약 75MB) -> data/extra/{persp,dewarp,ref}/
    python scripts/fetch_extra.py --docunet   # + DocUNet 벤치마크 원본 사진 130장 (344MB zip) -> data/extra/docunet/

출처와 라이선스는 data/extra_sources.csv. 라이선스가 없는 레포가 섞여 있어 이미지는 레포에 넣지 않는다.
"""
from __future__ import annotations

import argparse
import csv
import io
import os
import urllib.parse
import urllib.request
import zipfile

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXTRA = os.path.join(ROOT, "data", "extra")
DOCUNET_URL = "http://vision.cs.stonybrook.edu/~kema/docwarp/original.zip"


def get(url, timeout=120):
    req = urllib.request.Request(url, headers={"User-Agent": "docscan-fetch"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def save_image(data: bytes, path: str) -> bool:
    """이미지로 디코드되는 것만 PNG/JPG 그대로 저장한다."""
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return False
    with open(path, "wb") as fp:
        fp.write(data)
    return True


def fetch_github():
    rows = list(csv.DictReader(open(os.path.join(ROOT, "data", "extra_sources.csv"), encoding="utf-8")))
    n = 0
    for r in rows:
        out_dir = os.path.join(EXTRA, r["set"])
        os.makedirs(out_dir, exist_ok=True)
        ext = os.path.splitext(r["path"])[1].lower().replace("jpeg", "jpg")
        out = os.path.join(out_dir, r["id"] + ext)
        if os.path.exists(out):
            n += 1
            continue
        url = f"https://raw.githubusercontent.com/{r['repo']}/{r['branch']}/{urllib.parse.quote(r['path'])}"
        try:
            ok = save_image(get(url), out)
        except Exception as e:  # noqa: BLE001
            print("fail", r["id"], e)
            continue
        print(("ok  " if ok else "bad ") + r["id"], r["repo"], r["path"])
        n += ok
    print(f"{n}/{len(rows)} files -> {EXTRA}")


def fetch_docunet(zip_path=None):
    out_dir = os.path.join(EXTRA, "docunet")
    os.makedirs(out_dir, exist_ok=True)
    data = open(zip_path, "rb").read() if zip_path else get(DOCUNET_URL, timeout=1800)
    n = 0
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for info in z.infolist():
            base = os.path.basename(info.filename)
            if info.is_dir() or not base.lower().endswith((".jpg", ".png")) or base.startswith("._"):
                continue
            n += save_image(z.read(info), os.path.join(out_dir, base))
    print(f"docunet: {n} images -> {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--docunet", action="store_true", help="DocUNet 원본 사진도 받기 (344MB)")
    ap.add_argument("--docunet-zip", help="이미 받은 original.zip 경로")
    args = ap.parse_args()
    fetch_github()
    if args.docunet or args.docunet_zip:
        fetch_docunet(args.docunet_zip)
