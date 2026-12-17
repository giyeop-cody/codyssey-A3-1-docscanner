#!/usr/bin/env python3
"""(26차) cv19 에서 '원근만(L1) vs 전체(L4)' 차이가 큰 장 요약 시트.

    .venv/bin/python scripts/probe_cv19_summary.py
"""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from docscan.pipeline import scan  # noqa: E402

DATA = os.path.join(ROOT, "data", "images_recovered")
OUT = os.path.join(ROOT, "output", "dbg")
NAMES = ["16", "01", "10", "13", "14"]
H = 420


def fit(im, h):
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    s = h / im.shape[0]
    return cv2.resize(im, (max(1, round(im.shape[1] * s)), h), interpolation=cv2.INTER_AREA)


def main():
    rows = []
    for n in NAMES:
        img = cv2.imread(os.path.join(DATA, f"cv19_cv19_{n}.png"))
        r1 = scan(img, level=1, enhance_output=False)
        r4 = scan(img, level=4, enhance_output=False)
        rows.append((n, fit(r1.warped, H), fit(r4.warped, H)))
    w = max(t1.shape[1] + t4.shape[1] + 24 for _, t1, t4 in rows) + 16
    sheet = np.full((len(rows) * (H + 44) + 8, w, 3), 255, np.uint8)
    y = 4
    for n, t1, t4 in rows:
        x = 8
        for t, lab in ((t1, "L1 perspective only"), (t4, "L4 full pipeline")):
            sheet[y + 32:y + 32 + t.shape[0], x:x + t.shape[1]] = t
            cv2.putText(sheet, f"cv19_{n}  {lab}", (x + 4, y + 24), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 0, 200), 2, cv2.LINE_AA)
            x += t.shape[1] + 16
        y += H + 44
    p = os.path.join(OUT, "cv19_l1l4_summary.jpg")
    cv2.imwrite(p, sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("saved", p, sheet.shape)


if __name__ == "__main__":
    main()
