#!/usr/bin/env python3
"""(26차) cv19 20장을 '원근만(L1)' vs '전체(L4)'로 나란히 놓은 비교 시트를 만든다.

    .venv/bin/python scripts/probe_cv19_l1l4.py [--levels 1 4] [--rows 5]
"""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from docscan.pipeline import scan            # noqa: E402
from docscan.preprocess import scan_binarize  # noqa: E402

DATA = os.path.join(ROOT, "data", "images_recovered")
OUT = os.path.join(ROOT, "output", "dbg")


def fit(im, h):
    if im is None:
        return np.full((h, 300, 3), 235, np.uint8)
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    s = h / im.shape[0]
    return cv2.resize(im, (max(1, round(im.shape[1] * s)), h), interpolation=cv2.INTER_AREA)


def main(argv):
    levels = [1, 4]
    rows = 5
    if "--levels" in argv:
        i = argv.index("--levels")
        levels = [int(x) for x in argv[i + 1:i + 3]]
    if "--rows" in argv:
        rows = int(argv[argv.index("--rows") + 1])
    names = [f"{i:02d}" for i in range(1, 21)]
    os.makedirs(OUT, exist_ok=True)
    H = 380
    tiles = []
    for n in names:
        img = cv2.imread(os.path.join(DATA, f"cv19_cv19_{n}.png"))
        r = {lv: scan(img, level=lv, enhance_output=False) for lv in levels}
        row = [fit(img, H)] + [fit(r[lv].warped, H) for lv in levels]
        labels = ["input"] + [f"L{lv}" for lv in levels]
        tiles.append((n, row, labels, r))
        b1 = (r[levels[0]].straight_after or {}).get("bow")
        b4 = (r[levels[-1]].straight_after or {}).get("bow")
        print(f"cv19_{n}: L{levels[0]} bow={b1} L{levels[-1]} bow={b4} "
              f"shape {r[levels[0]].warped.shape[:2]} -> {r[levels[-1]].warped.shape[:2]}")
    for si in range(0, len(tiles), rows):
        chunk = tiles[si:si + rows]
        w = max(sum(t.shape[1] for t in row) + 12 * (len(row) - 1) for _, row, _, _ in chunk)
        sheet = np.full((len(chunk) * (H + 34) + 8, w + 8, 3), 255, np.uint8)
        y = 4
        for n, row, labels, _ in chunk:
            x = 4
            for t, lab in zip(row, labels):
                sheet[y + 26:y + 26 + t.shape[0], x:x + t.shape[1]] = t
                cv2.putText(sheet, f"cv19_{n} {lab}", (x + 4, y + 20), cv2.FONT_HERSHEY_SIMPLEX,
                            0.62, (0, 0, 200), 2, cv2.LINE_AA)
                x += t.shape[1] + 12
            y += H + 34
        p = os.path.join(OUT, f"cv19_l1l4_sheet_{si // rows + 1}.jpg")
        cv2.imwrite(p, sheet, [cv2.IMWRITE_JPEG_QUALITY, 86])
        print("saved", p, sheet.shape)


if __name__ == "__main__":
    main(sys.argv[1:])
