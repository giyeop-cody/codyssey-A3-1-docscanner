"""(10차) 텍스트 라인 곡면 dewarp 의 채택 기준 비교: 펴기 없음 | 9차 기준(처짐 > 2 & 처짐 감소) | 10차 기준(교차검증 이득).

빨간 선 = 펴진 결과에서 다시 찾은 텍스트 라인. 출력: results/figures/dewarp_v10.jpg
"""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import docscan.pipeline as P  # noqa: E402
from docscan.dewarp import text_lines  # noqa: E402
from docscan.preprocess import scan_binarize  # noqa: E402

CASES = [("docunet", "22_1"), ("docunet", "12_1"), ("docunet", "34_1"), ("images", "cv19_10"),
         ("images", "cv19_01"), ("dewarp", "ex_d12")]


def find(sub, stem):
    for ext in (".jpg", ".png"):
        p = os.path.join(ROOT, "data", "extra" if sub != "images" else "", sub, stem + ext)
        if os.path.exists(p):
            return p
    return None


def overlay(img):
    v = img.copy()
    t = max(2, img.shape[0] // 400)
    for xs, ys in text_lines(scan_binarize(img)):
        cv2.polylines(v, [np.stack([xs, ys], 1).astype(np.int32)], False, (0, 0, 255), t)
    return v


def run(img, gain, thr):
    g0 = P.DEWARP_GAIN
    P.DEWARP_GAIN = gain
    try:
        return P.scan(img, 2, straight_thr=thr, enhance_output=False)
    finally:
        P.DEWARP_GAIN = g0


tiles = []
for sub, stem in CASES:
    f = find(sub, stem)
    if f is None:
        continue
    img = cv2.imread(f)
    none = run(img, 1e9, 1e9)
    old = run(img, 1e9, 2.0)
    new = run(img, P.DEWARP_GAIN, 2.0)
    d = new.dewarp_info
    H = 380
    parts = []
    for r, name in ((none, "no text dewarp"), (old, "9th: bow>2"), (new, "10th: CV gain")):
        acc = "" if r is none else (" accepted" if r.dewarp_info.get("accepted") else " rejected")
        x = overlay(r.warped)
        x = cv2.resize(x, (int(x.shape[1] * H / x.shape[0]), H))
        x = cv2.copyMakeBorder(x, 22, 4, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        cv2.putText(x, name + acc, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 200), 1)
        parts.append(x)
    t = np.hstack(parts)
    lab = np.full((24, t.shape[1], 3), 255, np.uint8)
    cv2.putText(lab, f"{stem}  flat {d.get('flat_err')} / cv {d.get('cv_err')} px, model {d.get('model')}",
                (4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
    tiles.append(np.vstack([lab, t]))
    print(stem, d)
W = max(t.shape[1] for t in tiles)
tiles = [cv2.copyMakeBorder(t, 0, 8, 0, W - t.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t in tiles]
rows = [np.hstack(tiles[i:i + 2]) if i + 1 < len(tiles) else
        np.hstack([tiles[i], np.full_like(tiles[i], 255)]) for i in range(0, len(tiles), 2)]
cv2.imwrite(os.path.join(ROOT, "results", "figures", "dewarp_v10.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 82])
