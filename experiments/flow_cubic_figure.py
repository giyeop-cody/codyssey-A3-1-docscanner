"""(11차) 그림: 흐름을 잇지 않는 줄 버리기 (cv19_10 펜) + 3차 곡면 펴기 (page_dewarp d05 책 안쪽).
출력: results/figures/flow_cubic_v11.jpg"""
import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import docscan.dewarp as D  # noqa: E402
import docscan.pipeline as P  # noqa: E402

CASES = [("data/images/cv19_10.png", "cv19_10", ("FLOW_REJECT", "CUBIC_SHEET"), ("before", "flow-outlier lines removed")),
         (glob.glob("data/extra/dewarp/ex_d05.*")[0], "ex_d05", ("CUBIC_SHEET",), ("2D surface", "cubic sheet + surface"))]


def run(path, off):
    old = {k: getattr(D, k) for k in ("FLOW_REJECT", "CUBIC_SHEET")}
    for k in off:
        setattr(D, k, False)
    try:
        return P.scan(cv2.imread(path), level=3, enhance_output=False).warped
    finally:
        for k, v in old.items():
            setattr(D, k, v)


rows = []
for path, key, off, names in CASES:
    a, b = run(path, off), run(path, ())
    h = 640
    tiles = []
    for img, name in ((a, names[0]), (b, names[1])):
        t = cv2.resize(img, (int(img.shape[1] * h / img.shape[0]), h))
        cv2.putText(t, f"{key}: {name}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        tiles.append(t)
    rows.append(np.hstack([tiles[0], np.full((h, 8, 3), 255, np.uint8), tiles[1]]))
wmax = max(r.shape[1] for r in rows)
rows = [cv2.copyMakeBorder(r, 0, 8, 0, wmax - r.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for r in rows]
grid = np.vstack(rows)
k = min(1.0, 2200 / grid.shape[1])
cv2.imwrite("results/figures/flow_cubic_v11.jpg", cv2.resize(grid, None, fx=k, fy=k), [cv2.IMWRITE_JPEG_QUALITY, 85])
print("results/figures/flow_cubic_v11.jpg")
