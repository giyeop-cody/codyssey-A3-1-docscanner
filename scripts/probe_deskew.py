#!/usr/bin/env python3
"""(07) 펴기 뒤 남은 회전(deskew) 안전망을 격리 측정한다.

dewarp_surface 결과에서 글줄 기울기의 중앙값으로 남은 회전을 재고, 그만큼 돌렸을 때
정답과의 글자 겹침(wide_iou)이 좋아지는지 본다. 좋아지면 안전망을 켠다.
    .venv/bin/python scripts/probe_deskew.py
"""
from __future__ import annotations

import glob
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from eval_dewarp import _iou, bow_of                                   # noqa: E402
from docscan import dewarp as DW                                       # noqa: E402
from docscan.dewarp import text_lines                                  # noqa: E402
from docscan.geometry import order_points, warp                        # noqa: E402
from docscan.preprocess import scan_binarize                           # noqa: E402

DATA = os.path.join(ROOT, "data", "synth_bookwarp")
PAGES = sorted(p for p in glob.glob(os.path.join(DATA, "book_*.png")) if not p.endswith("_gt.png"))


def ink(img):
    return (scan_binarize(img) < 128).astype(np.uint8)


def wide_iou(a, b, r=64, step=8):
    if a.sum() < 50 or b.sum() < 50:
        return 0.0
    best = 0.0
    for dy in range(-r, r + 1, step):
        for dx in range(-r, r + 1, step):
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            best = max(best, _iou(cv2.warpAffine(a, M, (b.shape[1], b.shape[0])), b))
    return best


def skew_deg(binary):
    """글줄 기울기의 중앙값 (도). 줄이 없으면 0."""
    angs = []
    for xs, ys in text_lines(binary):
        if len(xs) < 30:
            continue
        k = np.polyfit(xs, ys, 1)
        if abs(k[0]) < 0.5:                      # 세로로 선 글자·도장은 제외
            angs.append(np.degrees(np.arctan(k[0])))
    return float(np.median(angs)) if angs else 0.0


def rotate(img, deg):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), deg, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def main():
    idx = json.load(open(os.path.join(DATA, "index.json")))["pages"]
    rows = []
    for i, p in enumerate(PAGES):
        name = os.path.basename(p)[:-4]
        gt = cv2.imread(os.path.join(DATA, idx[name]["gt"]))
        q = order_points(np.array(idx[name]["quad"], np.float64))
        wr = warp(cv2.imread(p), q, size=(gt.shape[1], gt.shape[0]))[0]
        out, info = DW.dewarp_surface(wr)
        a = skew_deg(ink(out))
        fixed = rotate(out, a)
        rows.append((name, a, wide_iou(ink(out), ink(gt)), wide_iou(ink(fixed), ink(gt)),
                     bow_of(out), bow_of(fixed), info.get("method")))
        n, a, i0, i1, b0, b1, m = rows[-1]
        print(f"{n} skew={a:+5.2f}deg ink {i0:.3f}->{i1:.3f} bow {b0:5.2f}->{b1:5.2f} {m}")
    A = np.array([r[1] for r in rows])
    print(f"\nskew  |med| {np.median(np.abs(A)):.3f}deg  max {np.abs(A).max():.3f}deg")
    print(f"ink   {np.mean([r[2] for r in rows]):.4f} -> {np.mean([r[3] for r in rows]):.4f}")
    print(f"bow   {np.mean([r[4] for r in rows]):.3f} -> {np.mean([r[5] for r in rows]):.3f}  (n={len(rows)})")


if __name__ == "__main__":
    main()
