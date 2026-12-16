"""(24차) 레이아웃 분석 예시 그림: 블록 종류(글·표·그림·그래프·사진)와 문단 상자.

python experiments/layout_examples.py  ->  results/figures/layout_examples.jpg, results/layout_examples.csv
"""
from __future__ import annotations

import csv
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from common import FIGURES, RESULTS  # noqa: E402
from docscan import layout  # noqa: E402
from docscan.pipeline import scan  # noqa: E402

PAGES = ["cv19_17", "cv19_18", "cv19_11", "cv19_09", "cv19_04", "cv19_03"]


def main():
    tiles, rows = [], []
    for name in PAGES:
        img = cv2.imread(f"data/images/{name}.png")
        if img is None:
            continue
        res = scan(img, level=1, enhance_output=False)
        flat = res.warped if res.warped is not None else img
        t = time.time()
        lay = layout.analyze(flat)
        dt = time.time() - t
        kinds = [b.kind for b in lay.blocks]
        rows.append({"page": name, "char_h": round(lay.char_h, 1), "sec": round(dt, 2),
                     **{k: kinds.count(k) for k in layout.COLORS},
                     "paragraphs": sum(len(b.paragraphs) for b in lay.blocks if b.kind == "text")})
        vis = layout.draw(flat, lay)
        s = 520 / vis.shape[0]
        vis = cv2.resize(vis, (int(vis.shape[1] * s), 520), interpolation=cv2.INTER_AREA)
        cv2.putText(vis, name, (6, 512), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        tiles.append(vis)
    rows_img = []
    for i in range(0, len(tiles), 3):
        r = tiles[i:i + 3]
        rows_img.append(np.hstack([np.pad(t, ((0, 0), (0, 6), (0, 0)), constant_values=255) for t in r]))
    wmax = max(r.shape[1] for r in rows_img)
    grid = np.vstack([np.pad(r, ((0, 6), (0, wmax - r.shape[1]), (0, 0)), constant_values=255) for r in rows_img])
    cv2.imwrite(os.path.join(FIGURES, "layout_examples.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 85])
    with open(os.path.join(RESULTS, "layout_examples.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
