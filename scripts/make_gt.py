"""(15차) 공개 테스트 이미지로 dewarp·후처리 정답(GT) 이미지를 만든다.

data/extra_sources.csv 의 GitHub 저장소에서 api.github.com 으로 원본을 받아 (data/extra/),
data/extra_gt_corners.json (또는 보정 corners) 로 평평하게 펴서 data/gt/<id>_flat.png,
후처리까지 한 것을 data/gt/<id>_clean.png 로 남긴다. manifest.csv 에 출처·라이선스를 적는.

    python scripts/make_gt.py            # 없는 이미지를 받고 GT 를 만든다
    python scripts/make_gt.py --no-fetch # 이미 있는 이미지만
"""
from __future__ import annotations

import argparse
import base64
import csv
import json
import os
import subprocess
import sys
import urllib.parse

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from docscan.geometry import order_points, warp  # noqa: E402
from docscan.preprocess import resize_max  # noqa: E402
from docscan.enhance import enhance  # noqa: E402

EXTRA = os.path.join(ROOT, "data", "extra")
GT = os.path.join(ROOT, "data", "gt")
SIDES = (1600, 1600)


def gh_json(path: str):
    r = subprocess.run(["gh", "api", path], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip()[:200])
    return json.loads(r.stdout)


def fetch(rows):
    os.makedirs(EXTRA, exist_ok=True)
    for r in rows:
        out = os.path.join(EXTRA, r["id"] + ".jpg")
        if os.path.exists(out) and os.path.getsize(out) > 0:
            continue
        p = f"repos/{r['repo']}/contents/{urllib.parse.quote(r['path'])}?ref={r['branch']}"
        meta = gh_json(p)
        blob = gh_json(f"repos/{r['repo']}/git/blobs/{meta['sha']}")
        open(out, "wb").write(base64.b64decode(blob["content"]))
        print("fetched", r["id"], blob.get("size"), r["repo"], r["path"])


def load_corners():
    corners = json.load(open(os.path.join(ROOT, "data", "extra_gt_corners.json")))
    corners = {k: v for k, v in corners.items() if not k.startswith("_")}
    corr = json.load(open(os.path.join(ROOT, "data", "extra_gt_corrections.json")))
    for k, v in corr.items():
        if k.startswith("_"):
            continue
        if isinstance(v, dict) and v.get("corners") is not None:
            corners[k] = v["corners"]
    return corners


def flatten_paper(img, k: int = 25, ratio: float = 0.06):
    """정답 이미지용 종이 균일화: 넓은 그림자를 남기지 않는다.

    정답은 '이상적으로 스캔한 모습'이어야 하므로, 문서 알고리즘의 후처리가 남기는 넓은 그림자까지 지운다.
    어두운 글자·그림을 지운 밝은 종이색만으로 배경을 추정하고(밝기 팽창 + 블러) 나눈다. 글자의 대비는 남는다.
    """
    h, w = img.shape[:2]
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mx = cv2.dilate(img, ker)
    bg = cv2.GaussianBlur(mx, (0, 0), max(8, ratio * min(h, w))).astype(np.float32)
    paper = np.percentile(bg.mean(axis=2), 90)
    out = img.astype(np.float32) * (paper / np.maximum(bg, 1e-3))
    return np.clip(out, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-fetch", action="store_true")
    args = ap.parse_args()
    rows = list(csv.DictReader(open(os.path.join(ROOT, "data", "extra_sources.csv"))))
    if not args.no_fetch:
        fetch(rows)
    os.makedirs(GT, exist_ok=True)
    corners = load_corners()
    src = {r["id"]: r for r in rows}
    man = open(os.path.join(GT, "manifest.csv"), "w", newline="")
    w = csv.writer(man)
    w.writerow(["id", "source_repo", "source_path", "license", "gt_corners", "flat", "clean"])
    made = 0
    for i, r in enumerate(rows):
        p = os.path.join(EXTRA, r["id"] + ".jpg")
        if not os.path.exists(p):
            continue
        img = cv2.imread(p)
        if img is None:
            print("cannot read", p)
            continue
        c = corners.get(r["id"])
        if c is None:
            continue
        q = order_points(np.asarray(c, np.float64))
        if not (img.shape[1] * 0.2 < np.linalg.norm(q[1] - q[0]) < img.shape[1] * 1.5):
            print("corners out of range", r["id"])
            continue
        flat, _ = warp(img, q, mode="auto")
        flat, _ = resize_max(flat, max(SIDES))
        cv2.imwrite(os.path.join(GT, r["id"] + "_flat.png"), flat)
        try:
            clean, _, info = enhance(flat, None, crop=False)
            clean = flatten_paper(clean)
            cv2.imwrite(os.path.join(GT, r["id"] + "_clean.png"), clean)
            note = "ok"
        except Exception as e:  # 후처리가 죽어도 기하 정답은 남긴다
            note = "enhance failed: " + repr(e)[:80]
        w.writerow([r["id"], r["repo"], r["path"], r["license"], "extra_gt_corners.json", 1, 1 if note == "ok" else 0])
        made += 1
        print(r["id"], flat.shape, note)
    man.close()
    print(f"{made} GT pairs -> {GT}")


if __name__ == "__main__":
    main()
