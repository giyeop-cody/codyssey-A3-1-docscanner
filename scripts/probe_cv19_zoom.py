#!/usr/bin/env python3
"""(26차) cv19 후보 장의 L1/L4 를 full-res 로 세로로 쌓아 비교한다.

    .venv/bin/python scripts/probe_cv19_zoom.py 09 11 13 16 18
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


def main(names):
    os.makedirs(OUT, exist_ok=True)
    for n in names:
        img = cv2.imread(os.path.join(DATA, f"cv19_cv19_{n}.png"))
        r1 = scan(img, level=1, enhance_output=False)
        r4 = scan(img, level=4, enhance_output=False)
        a, b = r1.warped, r4.warped
        h = max(a.shape[0], b.shape[0])
        w = max(a.shape[1], b.shape[1]) + 8
        sheet = np.full((h * 2 + 70, w, 3), 255, np.uint8)
        sheet[30:30 + a.shape[0], 0:a.shape[1]] = a
        sheet[h + 60:h + 60 + b.shape[0], 0:b.shape[1]] = b
        cv2.putText(sheet, f"cv19_{n} L1 (perspective only)", (6, 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 0, 200), 2, cv2.LINE_AA)
        cv2.putText(sheet, f"cv19_{n} L4 (full)", (6, h + 52), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 0, 200), 2, cv2.LINE_AA)
        p = os.path.join(OUT, f"cv19_{n}_l1l4_zoom.jpg")
        cv2.imwrite(p, sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
        print("saved", p, sheet.shape)


if __name__ == "__main__":
    main(sys.argv[1:] or ["09", "11", "13", "16", "18"])
