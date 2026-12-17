"""(9차) 콜라주(cv19_20) 패널 분할 결과: 이음매 위치, 패널별 검출 사각형, 펴진 결과.

출력: results/figures/collage_panels.jpg (위: 원본 + 이음매/패널별 사각형, 아래: 패널별 펴진 결과 | 후처리)
"""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from docscan.multi import scan_panels  # noqa: E402

img = cv2.imread(os.path.join(ROOT, "data", "images", "cv19_20.png"))
if img is None:
    sys.exit("data/images/cv19_20.png 가 없다 (scripts/fetch_images.py)")
vis = img.copy()
tiles = []
for i, (box, res) in enumerate(scan_panels(img, level=3), 1):
    x0, y0, x1, y1 = box
    cv2.rectangle(vis, (x0, y0), (x1 - 1, y1 - 1), (255, 0, 255), 3)
    ok = res.valid and res.quad is not None
    if res.quad is not None:
        q = (np.asarray(res.quad, np.float32) + [x0, y0]).astype(np.int32)
        cv2.polylines(vis, [q], True, (0, 0, 255) if ok else (0, 200, 255), 3)
    cv2.putText(vis, str(i), (x0 + 8, y0 + 34), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 0, 255), 3)
    print(i, box, res.stage, res.valid)
    if res.warped is None:
        continue
    H = 220
    parts = [cv2.resize(p, (max(1, int(p.shape[1] * H / p.shape[0])), H)) for p in (res.warped, res.clean)]
    t = np.hstack([parts[0], np.full((H, 4, 3), 128, np.uint8), parts[1]])
    t = cv2.copyMakeBorder(t, 22, 4, 4, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.putText(t, f"{i} {res.stage}{'' if ok else ' (gate fail)'}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 200), 1)
    tiles.append(t)
W = 1400
top = cv2.resize(vis, (W, int(vis.shape[0] * W / vis.shape[1])))
rows, row, wsum = [], [], 0
for t in tiles:
    if wsum + t.shape[1] > W and row:
        rows.append(row); row, wsum = [], 0
    row.append(t); wsum += t.shape[1]
rows.append(row)
out = [top]
for r in rows:
    h = max(t.shape[0] for t in r)
    r = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t in r]
    s = np.hstack(r)
    s = cv2.copyMakeBorder(s, 0, 0, 0, max(0, W - s.shape[1]), cv2.BORDER_CONSTANT, value=(255, 255, 255))[:, :W]
    out.append(s)
cv2.imwrite(os.path.join(ROOT, "results", "figures", "collage_panels.jpg"), np.vstack(out), [cv2.IMWRITE_JPEG_QUALITY, 80])
